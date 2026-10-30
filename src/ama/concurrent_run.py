"""Bounded episode scheduling around the ordinary run loop.

Every worker owns its model, Agent, tool client and recorder. Child records are
retained; the parent is an ordinary run consumable by the unchanged evaluator.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import math
from pathlib import Path
import threading
import time
from uuid import uuid4

from .data import load_dataset, resolve_dataset_dir, validate_visible_files
from .model import Model
from .recorder import Recorder, write_json


class BudgetModel(Model):
    def __init__(self, source, cancelled, deadline):
        super().__init__(source.name, source.config, source.timeout)
        self.cancelled, self.deadline = cancelled, deadline

    def complete(self, history, tools=None):
        self.last_usage = None
        self.last_response_metadata = None
        if self.cancelled.is_set() or (self.deadline is not None and time.monotonic() >= self.deadline):
            raise KeyboardInterrupt()
        if self.deadline is not None:
            self.timeout = min(self.timeout, max(.001, self.deadline - time.monotonic()))
        return super().complete(history, tools)


def execute_concurrent(dataset_dir, model, *, concurrency, max_run_seconds=None,
                       episode_ids=None, split=None, runs_root=Path('runs'),
                       instruction_file=None, tools_path=None, max_calls=8,
                       remote_tools=None, model_factory=None):
    from .runner import execute
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or not 1 <= concurrency <= 128:
        raise ValueError('concurrency must be between 1 and 128')
    if max_run_seconds is not None and (not math.isfinite(max_run_seconds) or max_run_seconds <= 0):
        raise ValueError('max_run_seconds must be positive')
    if max_calls < 1:
        raise ValueError('max_calls must be positive')
    if episode_ids and split:
        raise ValueError('choose episode or split')
    dataset = load_dataset(resolve_dataset_dir(dataset_dir))
    validate_visible_files(dataset)
    episodes = ([dataset.select(episode_id=e)[0] for e in dict.fromkeys(episode_ids)]
                if episode_ids else dataset.select(split=split))
    if not episodes:
        raise ValueError('no episodes selected')
    recorder = Recorder(runs_root, dataset=dataset, episodes=episodes, mode='run',
                        model=model, max_calls=max_calls, tools_path=tools_path)
    recorder.manifest.update(concurrency=concurrency, max_run_seconds=max_run_seconds,
                             scheduling='independent_episode_workers', child_runs={})
    write_json(recorder.run_dir / 'manifest.json', recorder.manifest)
    cancelled = threading.Event()
    deadline = time.monotonic() + max_run_seconds if max_run_seconds is not None else None
    started = time.monotonic()
    pending = iter(episodes)
    finished = set()
    termination = 'completed'
    stopping_category = None

    def worker(episode):
        independent = model_factory() if model_factory else BudgetModel(model, cancelled, deadline)
        from .remote_tools.client import RemoteClient
        independent_tools = RemoteClient(remote_tools.config) if isinstance(remote_tools, RemoteClient) else remote_tools
        child_root = recorder.run_dir / 'episodes' / uuid4().hex
        try:
            return execute(dataset.folder, independent, episode_ids=[episode.id],
                           runs_root=child_root, instruction_file=instruction_file,
                           tools_path=tools_path, max_calls=max_calls, remote_tools=independent_tools,
                           _dataset=dataset)
        except Exception:
            children = list(child_root.glob('*/manifest.json'))
            if len(children) != 1:
                raise
            return children[0].parent

    def merge(episode, future):
        nonlocal termination, stopping_category
        rows = []
        try:
            child = future.result()
            manifest = json.loads((child / 'manifest.json').read_text())
            recorder.manifest['child_runs'][episode.id] = str(child.relative_to(recorder.run_dir))
            recorder.messages.update(json.loads((child / 'messages.json').read_text()))
            rows = [json.loads(line) for line in (child / 'decisions.jsonl').read_text().splitlines() if line]
            for line in (child / 'diagnostics.jsonl').read_text().splitlines():
                event = json.loads(line)
                recorder.append('diagnostics.jsonl', event)
                if event.get('kind') == 'model_call' and event.get('http_status') == 429:
                    stopping_category = 'provider_rate_limited'
                    cancelled.set()
            if manifest['termination'] != 'completed':
                termination = 'completed_with_errors'
        except BaseException as exc:
            termination = 'completed_with_errors'
            recorder.event('worker_error', episode_id=episode.id, category=type(exc).__name__)
        by_turn = {row['turn_id']: row for row in rows}
        for turn in episode.turns:
            row = by_turn.get(turn.id, {'episode_id': episode.id, 'turn_id': turn.id,
                'decision': None, 'termination': 'not_executed', 'error': 'worker_incomplete',
                'model_calls': 0, 'duration_ms': 0, 'usage': None, 'tool_status': 'not_run'})
            recorder.append('decisions.jsonl', row)
        finished.add(episode.id)
        recorder.append('workers.jsonl', {'episode_id': episode.id,
            'child_run': recorder.manifest['child_runs'].get(episode.id), 'status': 'recorded'})

    executor = ThreadPoolExecutor(max_workers=concurrency)
    active = {}
    try:
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                stopping_category = stopping_category or 'run_budget_exhausted'
                cancelled.set()
            while len(active) < concurrency and not cancelled.is_set():
                episode = next(pending, None)
                if episode is None:
                    break
                active[executor.submit(worker, episode)] = episode
            if not active:
                break
            try:
                done, _ = wait(active, timeout=.2, return_when=FIRST_COMPLETED)
            except KeyboardInterrupt:
                stopping_category = stopping_category or 'cancelled'
                cancelled.set()
                continue
            for future in done:
                merge(active.pop(future), future)
    except KeyboardInterrupt:
        stopping_category = stopping_category or 'cancelled'
        cancelled.set()
    finally:
        # In-flight requests have finite request timeouts. Let their normal
        # finally/context-manager paths persist diagnostics and delete sessions.
        cancelled.set()
        for future, episode in list(active.items()):
            merge(episode, future)
        executor.shutdown(wait=True, cancel_futures=True)
        for episode in episodes:
            if episode.id not in finished:
                for turn in episode.turns:
                    recorder.append('decisions.jsonl', {'episode_id': episode.id, 'turn_id': turn.id,
                        'decision': None, 'termination': 'not_executed', 'error': stopping_category or 'cancelled_or_budget',
                        'model_calls': 0, 'duration_ms': 0, 'usage': None, 'tool_status': 'not_run'})
        rows = [json.loads(line) for line in (recorder.run_dir / 'decisions.jsonl').read_text().splitlines()]
        if stopping_category == 'provider_rate_limited':
            termination = 'rate_limited'
        elif any(row['termination'] == 'interrupted' or row.get('error') in {
                'cancelled_or_budget', 'cancelled', 'run_budget_exhausted'} for row in rows):
            termination = 'interrupted'
        recorder.manifest.update(wall_seconds=round(time.monotonic() - started, 3),
                                 stopping_category=stopping_category,
                                 tool_status='error' if any(r.get('tool_status') == 'error' for r in rows) else 'ok')
        write_json(recorder.run_dir / 'messages.json', recorder.messages)
        recorder.finish(termination)
    return recorder.run_dir
