"""Opt-in, serial episode recovery around the standard Agent runner.

A retry starts a fresh episode and tool session. Every attempt is retained;
completed episodes are never retried. This is not an HTTP/tool-call retry layer.
"""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

from pydantic import Field

from .decisions import CURRENT_OUTPUT_CONTRACT_VERSION
from .model import Model
from .recorder import Recorder, write_json
from .regression.config import Strict
from .regression.inputs import BASE_FILES, canonical, digest


class RecoveryPolicy(Strict):
    request_interval_seconds: float = Field(default=0, ge=0)
    max_episode_attempts: int = Field(default=1, ge=1, le=10)
    cooldown_seconds: float = Field(default=60, gt=0)
    max_cooldown_seconds: float = Field(default=900, gt=0)
    max_rate_limit_recoveries: int = Field(default=4, ge=0, le=32)


    @property
    def pacing_only(self):
        return self.max_episode_attempts == 1 and self.max_rate_limit_recoveries == 0


def retry_after_seconds(value, *, now=None):
    """Retry-After is seconds or an HTTP date. Never shorten a server delay."""
    if not isinstance(value, str):
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0.0, date.timestamp() - (time.time() if now is None else now))
        except (TypeError, ValueError, OverflowError):
            return 0.0


class RequestGate:
    def __init__(self, interval, deadline, cancelled):
        self.interval, self.deadline, self.cancelled = interval, deadline, cancelled
        self.next_request = 0.0
        self.lock = threading.Lock()

    def wait_until(self, until):
        while True:
            now = time.monotonic()
            if self.cancelled.is_set() or now >= self.deadline:
                raise KeyboardInterrupt()
            remaining = until - now
            if remaining <= 0:
                return
            self.cancelled.wait(min(.2, remaining, self.deadline - now))

    def acquire(self):
        with self.lock:
            self.wait_until(self.next_request)
            self.next_request = time.monotonic() + self.interval


class PacedModel(Model):
    def __init__(self, source, gate):
        super().__init__(source.name, source.config, source.timeout)
        self.gate = gate

    def complete(self, history, tools=None):
        self.last_usage = None
        self.last_response_metadata = None
        return super().complete(history, tools)

    def _before_request(self):
        self.gate.acquire()
        self.timeout = min(self.timeout, max(.001, self.gate.deadline - time.monotonic()))


def execute_recovering(dataset_dir, model, *, policy, max_run_seconds, episode_ids=None,
                       split=None, runs_root=Path('runs'), instruction_file=None,
                       tools_path=None, max_calls=8, remote_tools=None, resume_runs=(),
                       model_factory=None, output_contract_version=CURRENT_OUTPUT_CONTRACT_VERSION):
    from .data import load_dataset, resolve_dataset_dir, validate_visible_files
    from .runner import execute, run_protocol
    from .remote_tools.client import ClientConfig, RemoteClient
    from .tools import local_tool_identity
    if remote_tools is not None and not isinstance(remote_tools, RemoteClient):
        remote_tools = RemoteClient(ClientConfig.model_validate(json.loads(Path(remote_tools).read_text())))
    policy = policy if isinstance(policy, RecoveryPolicy) else RecoveryPolicy.model_validate(policy)
    if max_run_seconds is None or max_run_seconds <= 0:
        raise ValueError('recovery requires a finite positive run budget')
    dataset = load_dataset(resolve_dataset_dir(dataset_dir))
    validate_visible_files(dataset)
    if episode_ids and split:
        raise ValueError('choose episode or split')
    episodes = ([dataset.select(episode_id=e)[0] for e in dict.fromkeys(episode_ids)]
                if episode_ids else dataset.select(split=split))
    if not episodes:
        raise ValueError('no episodes selected')
    _, protocol = run_protocol(dataset, instruction_file, output_contract_version)
    data_identity = canonical({f: digest(dataset.folder / f) for f in sorted(BASE_FILES)})
    remote_identity = remote_tools.config.model_dump(mode='json') if isinstance(remote_tools, RemoteClient) else None
    identity = canonical({'output_contract_version': output_contract_version, 'output_protocol': protocol,
        'input_files': data_identity, 'model': model.name,
        'model_config': model.config, 'max_calls': max_calls, 'timeout': model.timeout,
        'instruction': digest(Path(instruction_file)) if instruction_file else None,
        'remote_tools': remote_identity, 'local_tools': local_tool_identity(tools_path),
        'recovery': policy.model_dump(),
        'source_files': {p: digest(Path(__file__).parent / p) for p in
            ('runner.py', 'agent.py', 'model.py', 'recovery_run.py', 'data.py', 'decisions.py', 'tools.py')}})
    recorder = Recorder(runs_root, dataset=dataset, episodes=episodes, mode='run', model=model,
                        max_calls=max_calls, tools_path=tools_path,
                        output_contract_version=output_contract_version, output_protocol=protocol)
    recorder.manifest.update(concurrency=1, scheduling='serial_episode_recovery',
        recovery_policy=policy.model_dump(), recovery_identity=identity, child_runs={},
        resume_sources=[], max_run_seconds=max_run_seconds)
    started = time.monotonic()
    cancelled = threading.Event()
    gate = RequestGate(policy.request_interval_seconds, started + max_run_seconds, cancelled)
    selected, totals, attempts = {}, {}, {}
    expected = {ep.id: [t.id for t in ep.turns] for ep in episodes}
    stopping = None
    recoveries = 0
    consecutive_429 = 0
    first_attempt_ok = 0
    imported_calls = 0

    def import_attempt(child, eid, *, resumed=False):
        nonlocal imported_calls
        child_manifest = json.loads((child / 'manifest.json').read_text())
        if (child_manifest.get('output_contract_version') != output_contract_version
                or child_manifest.get('output_protocol') != protocol):
            raise ValueError('attempt output protocol mismatch')
        rows = [json.loads(x) for x in (child / 'decisions.jsonl').read_text().splitlines() if x]
        if [r['turn_id'] for r in rows] != expected[eid] or any(r['episode_id'] != eid for r in rows):
            raise ValueError('attempt cohort mismatch')
        events = [json.loads(x) for x in (child / 'diagnostics.jsonl').read_text().splitlines() if x]
        for event in events:
            recorder.append('diagnostics.jsonl', {**event, 'attempt_source': str(child), 'resumed': resumed})
        recorder.messages.update(json.loads((child / 'messages.json').read_text()))
        for row in rows:
            key = (eid, row['turn_id'])
            totals[key] = totals.get(key, 0) + row.get('model_calls', 0)
        selected[eid] = rows
        attempts[eid] = attempts.get(eid, 0) + 1
        if resumed:
            imported_calls += sum(r.get('model_calls', 0) for r in rows)
        return rows, events

    # Resume only selected successful attempts from a matching configuration.
    # Copy their evidence locally; do not rely on writable previous directories.
    for old in map(Path, resume_runs):
        manifest = json.loads((old / 'manifest.json').read_text())
        if (manifest.get('output_contract_version') != output_contract_version
                or manifest.get('output_protocol') != protocol):
            raise ValueError('resume output protocol mismatch')
        if manifest.get('recovery_identity') != identity or manifest.get('expected_turns') != expected:
            raise ValueError('resume fingerprint mismatch')
        for eid, relative in manifest.get('child_runs', {}).items():
            if eid in selected:
                continue
            child = old / relative
            rows = [json.loads(x) for x in (child / 'decisions.jsonl').read_text().splitlines() if x]
            if rows and all(r.get('termination') == 'completed' and r.get('decision') is not None for r in rows):
                import shutil
                copy = recorder.run_dir / 'episodes' / uuid4().hex
                shutil.copytree(child, copy)
                import_attempt(copy, eid, resumed=True)
                recorder.manifest['child_runs'][eid] = str(copy.relative_to(recorder.run_dir))
        recorder.manifest['resume_sources'].append({'manifest_sha256': digest(old / 'manifest.json')})

    try:
        for episode in episodes:
            eid = episode.id
            if eid in selected:
                continue
            for attempt in range(1, policy.max_episode_attempts + 1):
                gate.wait_until(time.monotonic())
                independent = model_factory() if model_factory else PacedModel(model, gate)
                client = RemoteClient(remote_tools.config) if isinstance(remote_tools, RemoteClient) else remote_tools
                child_root = recorder.run_dir / 'episodes' / uuid4().hex
                try:
                    child = execute(dataset.folder, independent, episode_ids=[eid], runs_root=child_root,
                        instruction_file=instruction_file, tools_path=tools_path, max_calls=max_calls,
                        remote_tools=client, _dataset=dataset, output_contract_version=output_contract_version,
                        trace_enabled=False)
                except Exception:
                    found = list(child_root.glob('*/manifest.json'))
                    if len(found) != 1:
                        raise
                    child = found[0].parent
                rows, events = import_attempt(child, eid)
                recorder.manifest['child_runs'][eid] = str(child.relative_to(recorder.run_dir))
                calls = [e for e in events if e.get('kind') == 'model_call']
                limited = [e for e in calls if e.get('http_status') == 429]
                success = all(r.get('termination') == 'completed' for r in rows)
                first_attempt_ok += int(attempt == 1 and success)
                recorder.append('attempts.jsonl', {'episode_id': eid, 'attempt': attempt,
                    'child_run': str(child.relative_to(recorder.run_dir)), 'completed': success,
                    'http_429': len(limited), 'model_calls': len(calls)})
                write_json(recorder.run_dir / 'manifest.json', recorder.manifest)
                if any(r.get('termination') == 'interrupted' for r in rows):
                    stopping = 'cancelled_or_budget'
                    break
                if success:
                    consecutive_429 = 0
                    break
                # Invalid Decisions and medical answers are final model outputs.
                # Only operational/model-response failures permit a fresh session.
                retryable = any(r.get('termination') == 'api_error' for r in rows)
                cleanup_ok = all(r.get('tool_status', 'ok') != 'error' for r in rows) and not any(
                    e.get('kind') == 'remote_cleanup' and e.get('status') != 'ok' for e in events)
                if not retryable or not cleanup_ok:
                    break
                if limited:
                    consecutive_429 += 1
                    if recoveries >= policy.max_rate_limit_recoveries:
                        stopping = 'provider_recovery_exhausted'
                        break
                    retry_after = max(retry_after_seconds(e.get('rate_limit_headers', {}).get('retry-after')) for e in limited)
                    delay = max(retry_after, min(policy.max_cooldown_seconds,
                        policy.cooldown_seconds * 2 ** (consecutive_429 - 1)))
                    recoveries += 1
                else:
                    delay = policy.cooldown_seconds
                # The delay applies before ANY next request, even when this
                # episode has exhausted its own attempts.
                gate.next_request = max(gate.next_request, time.monotonic() + delay)
                if attempt == policy.max_episode_attempts:
                    break
                recorder.event('episode_recovery', episode_id=eid, after_attempt=attempt,
                    delay_seconds=delay, new_independent_session=True, reason='http_429' if limited else 'api_error')
                gate.wait_until(time.monotonic() + delay)
            if stopping:
                break
    except KeyboardInterrupt:
        stopping = 'cancelled_or_budget'
    finally:
        if stopping is None and time.monotonic() >= gate.deadline:
            stopping = 'cancelled_or_budget'
        cancelled.set()
        for episode in episodes:
            eid = episode.id
            for turn in episode.turns:
                row = next((r for r in selected.get(eid, []) if r['turn_id'] == turn.id), None)
                if row is None:
                    row = {'episode_id': eid, 'turn_id': turn.id, 'decision': None,
                        'termination': 'not_executed', 'error': stopping or 'not_executed',
                        'model_calls': 0, 'duration_ms': 0, 'usage': None, 'tool_status': 'not_run'}
                else:
                    row = {**row, 'selected_attempt_model_calls': row.get('model_calls', 0),
                           'episode_attempts': attempts[eid]}
                    # All attempts count toward the per-turn call budget/accounting.
                    row['model_calls'] = totals[(eid, turn.id)]
                recorder.append('decisions.jsonl', row)
        all_rows = [json.loads(x) for x in (recorder.run_dir / 'decisions.jsonl').read_text().splitlines()]
        recorder.manifest.update(stopping_category=stopping, wall_seconds=round(time.monotonic()-started, 3),
            first_attempt_completed_episodes=first_attempt_ok, recovered_episodes=sum(v>1 for v in attempts.values()),
            imported_model_calls=imported_calls, rate_limit_recoveries=recoveries,
            total_episode_attempts=sum(attempts.values()),
            tool_status='error' if any(r.get('tool_status')=='error' for r in all_rows) else 'ok')
        write_json(recorder.run_dir / 'messages.json', recorder.messages)
        recorder.finish('interrupted' if stopping=='cancelled_or_budget' else
            'recovery_exhausted' if stopping else 'completed' if all(r['termination']=='completed' for r in all_rows)
            else 'completed_with_errors')
    return recorder.run_dir
