"""Scheduling, request pacing and independent worker state."""
import json
from pathlib import Path
import threading
import time
import io
import shutil
import pytest
from ama.concurrent_run import execute_concurrent
from ama.model import ModelError
from ama.regression.execution import (ExecutionConfig, assess_run, compare, container_command,
                                      classify_scored_run, numeric_summary, project_targets, write_reports)
from ama.regression.inputs import InputLock
from tests.support.fakes import FakeModel
from tests.support.data import dataset
from tests.support.data import answer

def test_workers_overlap_bound_isolation_and_standard_eval_shape(tmp_path):
    root = dataset(tmp_path, two=True)
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    counters = {'active': 0, 'peak': 0}
    models = []

    class Worker(FakeModel):
        def complete(self, history, tools=None):
            with lock:
                counters['active'] += 1
                counters['peak'] = max(counters['peak'], counters['active'])
            try:
                barrier.wait(timeout=3)
                time.sleep(.01)
                return super().complete(history, tools)
            finally:
                with lock:
                    counters['active'] -= 1

    def factory():
        model = Worker(answer('t1'), answer('t2'))
        models.append(model)
        return model

    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs', model_factory=factory)
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert counters['peak'] == 2
    assert len(models) == 2 and models[0] is not models[1]
    assert all(len(model.requests[0][0]) == 2 and len(model.requests[1][0]) == 4 for model in models)
    assert manifest['termination'] == 'completed'
    assert len(manifest['child_runs']) == 2
    assert len(rows) == 4 and {r['episode_id'] for r in rows} == {'ep', 'other'}
    from ama.cli import _eval_run
    assert _eval_run(run) == 0

def test_worker_failure_is_not_hidden_and_calls_persist(tmp_path):
    root = dataset(tmp_path, two=True)
    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(ModelError('failed request')))
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    events = [json.loads(x) for x in (run / 'diagnostics.jsonl').read_text().splitlines()]
    assert manifest['termination'] == 'completed_with_errors'
    assert len(rows) == 4
    assert sum(r['model_calls'] for r in rows) == 2
    assert sum(e['kind'] == 'model_call' for e in events) == 2
    assert all(r['decision'] is None for r in rows)

def test_first_429_stops_scheduling_without_retrying_or_losing_denominator(tmp_path):
    root = dataset(tmp_path, two=True)
    created = []
    def factory():
        created.append(1)
        return FakeModel(ModelError('rate limited', http_status=429))
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs', model_factory=factory)
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    events = [json.loads(x) for x in (run / 'diagnostics.jsonl').read_text().splitlines()]
    assert len(created) == 1
    assert manifest['termination'] == 'rate_limited' and manifest['stopping_category'] == 'provider_rate_limited'
    assert len(rows) == 4 and sum(r['model_calls'] for r in rows) == 1
    assert sum(e['kind'] == 'model_call' for e in events) == 1
    assert all(r['error'] == 'provider_rate_limited' for r in rows if r['episode_id'] == 'other')
    lock = InputLock.model_validate({'schema': 'ama-regression-input-v1', 'benchmark': 'rocov2',
        'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'source_lock_sha256': '0' * 64,
        'episode_ids': manifest['episode_ids'], 'expected_turns': manifest['expected_turns'],
        'files': {}, 'artifact_files': {}})
    diagnostics = assess_run(run, lock)['output_diagnostics']
    assert diagnostics['unrecoverable_decisions'] == 0
    assert diagnostics['model_error_turns'] == 1 and diagnostics['not_executed_turns'] == 3

def test_worker_limit_applies_across_multiple_batches_and_dataset_loaded_once(tmp_path, monkeypatch):
    from tests.support.data import example, write_dataset
    root = tmp_path / 'data'; root.mkdir()
    episodes = [{**example(), 'id': str(i)} for i in range(6)]
    write_dataset(root, episodes)
    (root / 'instructions.txt').write_text('Synthetic test.')
    lock = threading.Lock(); state = {'active': 0, 'peak': 0, 'models': 0}

    class Slow(FakeModel):
        def complete(self, history, tools=None):
            with lock:
                state['active'] += 1; state['peak'] = max(state['peak'], state['active'])
            try:
                time.sleep(.01)
                return super().complete(history, tools)
            finally:
                with lock:
                    state['active'] -= 1

    def factory():
        with lock:
            state['models'] += 1
        return Slow(answer('t1'), answer('t2'))

    monkeypatch.setattr('ama.runner.load_dataset', lambda *a, **k: pytest.fail('worker reloaded full dataset'))
    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs', model_factory=factory)
    assert state == {'active': 0, 'peak': 2, 'models': 6}
    assert len((run / 'workers.jsonl').read_text().splitlines()) == 6

def test_deadline_prevents_new_model_calls_and_keeps_expected_rows(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import ama.concurrent_run as scheduler
    root = dataset(tmp_path, two=True)
    monkeypatch.setenv('TEST_MODEL_KEY', 'only-for-offline-tests')
    from ama.model import Model
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test', 'api_key_env': 'TEST_MODEL_KEY'})
    calls = []
    # Hold the scheduler clock before its deadline until the first admitted
    # request completes. Dataset/recorder setup time cannot consume this budget.
    now = [100.0]
    monkeypatch.setattr(scheduler, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    def complete(self, history, tools=None):
        assert now[0] < self.deadline
        calls.append(1)
        now[0] = self.deadline + 1
        return {'role': 'assistant', 'content': answer('t1')}

    monkeypatch.setattr(Model, 'complete', complete)
    run = execute_concurrent(root, source, concurrency=1, max_run_seconds=1, runs_root=tmp_path / 'runs')
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert len(calls) == 1
    assert manifest['termination'] == 'interrupted'
    assert manifest['stopping_category'] == 'run_budget_exhausted'
    assert sum(r['termination'] == 'completed' for r in rows) == 1
    assert len(rows) == 4 and any(r['termination'] == 'not_executed' for r in rows)

def test_cancelled_followup_does_not_reuse_previous_token_usage(monkeypatch):
    from ama.concurrent_run import BudgetModel
    from ama.model import Model
    monkeypatch.setenv('TEST_MODEL_KEY', 'synthetic-key')
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test', 'api_key_env': 'TEST_MODEL_KEY'})
    cancelled = threading.Event(); cancelled.set()
    model = BudgetModel(source, cancelled, None)
    model.last_usage = {'total_tokens': 123}
    with pytest.raises(KeyboardInterrupt):
        model.complete([])
    assert model.last_usage is None

def test_concurrent_pacing_spaces_starts_without_serializing_requests(tmp_path, monkeypatch):
    import urllib.request
    from ama.model import Model
    from ama.runner import execute
    root = dataset(tmp_path, two=True)
    monkeypatch.setenv('TEST_MODEL_KEY', 'synthetic')
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test',
                            'api_key_env': 'TEST_MODEL_KEY'})
    starts = []
    lock = threading.Lock()
    active = peak = 0
    barrier = threading.Barrier(2)

    def send(request, timeout):
        nonlocal active, peak
        with lock:
            starts.append(time.monotonic())
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=3)
            return io.BytesIO(json.dumps({'choices': [{'message': {
                'role': 'assistant', 'content': answer('t1')}, 'finish_reason': 'stop'}]}).encode())
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(urllib.request, 'urlopen', send)
    run = execute(root, source, concurrency=2, max_run_seconds=10,
                  recovery={'request_interval_seconds': .04, 'max_episode_attempts': 1,
                            'max_rate_limit_recoveries': 0}, runs_root=tmp_path/'runs')
    manifest = json.loads((run/'manifest.json').read_text())
    assert peak == 2 and len(starts) == 4
    assert all(b-a >= .035 for a, b in zip(starts, starts[1:]))
    assert manifest['concurrency'] == 2
    assert manifest['request_interval_seconds'] == .04
    assert manifest['termination'] == 'completed'
    rows = [json.loads(x) for x in (run/'decisions.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and all(r['decision']['turn_id'] == r['turn_id'] for r in rows)

def test_concurrent_pacing_rejects_retries_and_resume(tmp_path):
    from ama.runner import execute
    for options in [
        {'recovery': {'max_episode_attempts': 2}},
        {'recovery': {'max_episode_attempts': 1, 'max_rate_limit_recoveries': 0},
         'resume_runs': [tmp_path/'old']},
    ]:
        with pytest.raises(ValueError, match='no retries or resume'):
            execute(tmp_path, FakeModel(), concurrency=2, **options)
