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
from .decisions import CURRENT_OUTPUT_CONTRACT_VERSION
from .model import Model
from .recorder import Recorder, write_json


class BudgetModel(Model):
    def __init__(self, source, cancelled, deadline, gate=None, rate_limited=None):
        super().__init__(source.name, source.config, source.timeout)
        self.gate = gate
        self.cancelled, self.deadline = cancelled, deadline
        self.rate_limited = rate_limited

    def complete(self, history, tools=None):
        self.last_usage = None
        self.last_response_metadata = None
        if self.cancelled.is_set() or (self.deadline is not None and time.monotonic() >= self.deadline):
            raise KeyboardInterrupt()
        return super().complete(history, tools)

    def _before_request(self):
        if self.gate is not None:
            self.gate.acquire()
        if self.cancelled.is_set() or (self.deadline is not None and time.monotonic() >= self.deadline):
            raise KeyboardInterrupt()
        if self.deadline is not None:
            self.timeout = min(self.timeout, max(.001, self.deadline - time.monotonic()))

    def _on_http_error(self, status):
        if status == 429:
            if self.rate_limited is not None:
                self.rate_limited.set()
            self.cancelled.set()


def execute_concurrent(dataset_dir, model, *, concurrency, max_run_seconds=None,
                       episode_ids=None, split=None, runs_root=Path('runs'),
                       instruction_file=None, tools_path=None, max_calls=8,
                       remote_tools=None, model_factory=None, request_interval_seconds=0,
                       output_contract_version=CURRENT_OUTPUT_CONTRACT_VERSION):
    from .runner import execute, run_protocol
    if not isinstance(concurrency, int) or isinstance(concurrency, bool) or not 1 <= concurrency <= 128:
        raise ValueError('concurrency must be between 1 and 128')
    if max_run_seconds is not None and (not math.isfinite(max_run_seconds) or max_run_seconds <= 0):
        raise ValueError('max_run_seconds must be positive')
    if not math.isfinite(request_interval_seconds) or request_interval_seconds < 0:
        raise ValueError('request_interval_seconds must be finite and nonnegative')
    if request_interval_seconds and model_factory is not None:
        raise ValueError('paced workers require the standard model client')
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
    _, protocol = run_protocol(dataset, instruction_file, output_contract_version)
    recorder = Recorder(runs_root, dataset=dataset, episodes=episodes, mode='run',
                        model=model, max_calls=max_calls, tools_path=tools_path,
                        output_contract_version=output_contract_version, output_protocol=protocol)
    recorder.manifest.update(concurrency=concurrency, max_run_seconds=max_run_seconds,
                             scheduling='independent_episode_workers', child_runs={},
                             request_interval_seconds=request_interval_seconds)
    write_json(recorder.run_dir / 'manifest.json', recorder.manifest)
    cancelled = threading.Event()
    rate_limited = threading.Event()
    deadline = time.monotonic() + max_run_seconds if max_run_seconds is not None else None
    from .recovery_run import RequestGate
    gate = RequestGate(request_interval_seconds, deadline or math.inf, cancelled) if request_interval_seconds else None
    started = time.monotonic()
    pending = iter(episodes)
    finished = set()
    termination = 'completed'
    stopping_category = None
    progress = {'schema': 'ama-run-progress-v1', 'total': len(episodes),
                'total_turns': sum(len(ep.turns) for ep in episodes), 'started': 0,
                'finished': 0, 'completed': 0, 'active': 0, 'execution_failed': 0,
                'interrupted': 0, 'parsed_decisions': 0}

    def persist_progress():
        # No IDs, text, paths or credentials; optional telemetry cannot fail a run.
        try:
            write_json(recorder.run_dir / 'progress.json', progress)
        except OSError:
            pass

    persist_progress()

    def worker(episode):
        independent = model_factory() if model_factory else BudgetModel(model, cancelled, deadline, gate, rate_limited)
        from .remote_tools.client import RemoteClient
        independent_tools = RemoteClient(remote_tools.config) if isinstance(remote_tools, RemoteClient) else remote_tools
        child_root = recorder.run_dir / 'episodes' / uuid4().hex
        try:
            return execute(dataset.folder, independent, episode_ids=[episode.id],
                           runs_root=child_root, instruction_file=instruction_file,
                           tools_path=tools_path, max_calls=max_calls, remote_tools=independent_tools,
                           _dataset=dataset, output_contract_version=output_contract_version, trace_enabled=False)
        except Exception:
            children = list(child_root.glob('*/manifest.json'))
            if len(children) != 1:
                raise
            return children[0].parent

    def merge(episode, future):
        nonlocal termination, stopping_category
        rows = []
        worker_failed = False
        child_termination = None
        child_tool_error = False
        try:
            child = future.result()
            manifest = json.loads((child / 'manifest.json').read_text())
            child_termination = manifest.get('termination')
            child_tool_error = manifest.get('tool_status') == 'error'
            if (manifest.get('output_contract_version') != output_contract_version
                    or manifest.get('output_protocol') != protocol):
                raise ValueError('child output protocol mismatch')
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
            worker_failed = True
            termination = 'completed_with_errors'
            recorder.event('worker_error', episode_id=episode.id, category=type(exc).__name__)
        by_turn = {row['turn_id']: row for row in rows}
        for turn in episode.turns:
            row = by_turn.get(turn.id, {'episode_id': episode.id, 'turn_id': turn.id,
                'decision': None, 'termination': 'not_executed', 'error': 'worker_incomplete',
                'model_calls': 0, 'duration_ms': 0, 'usage': None, 'tool_status': 'not_run'})
            recorder.append('decisions.jsonl', row)
        finished.add(episode.id)
        progress['finished'] += 1
        progress['active'] -= 1
        complete = len(rows) == len(episode.turns) and all(
            by_turn.get(turn.id, {}).get('termination') not in {None, 'not_executed', 'interrupted'}
            for turn in episode.turns)
        progress['completed'] += int(complete)
        progress['execution_failed'] += int(worker_failed or child_tool_error or child_termination == 'error' or any(
            row.get('termination') in {'api_error', 'error', 'call_limit'} or row.get('tool_status') == 'error'
            for row in rows))
        progress['interrupted'] += int(child_termination == 'interrupted' or any(
            row.get('termination') == 'interrupted' for row in rows))
        progress['parsed_decisions'] += sum(isinstance(row.get('decision'), dict) for row in rows)
        persist_progress()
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
                progress['started'] += 1
                progress['active'] += 1
                persist_progress()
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
        if rate_limited.is_set():
            stopping_category = 'provider_rate_limited'
        elif stopping_category is None and deadline is not None and time.monotonic() >= deadline:
            stopping_category = 'run_budget_exhausted'
        if stopping_category == 'provider_rate_limited':
            termination = 'rate_limited'
        elif stopping_category in {'cancelled', 'run_budget_exhausted', 'cancelled_or_budget'}:
            termination = 'interrupted'
        elif any(row['termination'] == 'interrupted' or row.get('error') in {
                'cancelled_or_budget', 'cancelled', 'run_budget_exhausted'} for row in rows):
            termination = 'interrupted'
        recorder.manifest.update(wall_seconds=round(time.monotonic() - started, 3),
                                 stopping_category=stopping_category,
                                 tool_status='error' if any(r.get('tool_status') == 'error' for r in rows) else 'ok')
        write_json(recorder.run_dir / 'messages.json', recorder.messages)
        recorder.finish(termination)
        persist_progress()
    return recorder.run_dir
