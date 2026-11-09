"""Exercise the real request boundary without network or clinical data."""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import threading
import time
import urllib.error

import pytest

import ama.concurrent_run as concurrent
import ama.model as model_module
from ama.model import Model
from ama.recovery_run import PacedModel, RecoveryPolicy, RequestGate, execute_recovering
from tests.support.fakes import FakeModel
from tests.support.data import dataset


def final():
    return {'role': 'assistant', 'content': json.dumps({
        'answer': None, 'citations': [], 'reasoning_summary': 'Unavailable.'})}


def response():
    return io.BytesIO(json.dumps({'choices': [{'message': final(), 'finish_reason': 'stop'}]}).encode())


@pytest.fixture
def source(monkeypatch):
    monkeypatch.setenv('SCHEDULER_TEST_KEY', 'synthetic')
    return Model('test', {'base_url': 'http://unused.invalid', 'model': 'test',
                         'api_key_env': 'SCHEDULER_TEST_KEY'})


@pytest.mark.parametrize('worker_kind', ['concurrent', 'recovery'])
def test_slow_payload_preparation_cannot_bunch_http_starts(monkeypatch, source, worker_kind):
    gate = RequestGate(.08, time.monotonic() + 5, threading.Event())
    slow_preparing = threading.Event()
    fast_sent = threading.Event()
    starts = []

    def wire(history):
        if history[0]['content'] == 'slow':
            slow_preparing.set()
            assert fast_sent.wait(2)
        return history

    def send(request, **kwargs):
        starts.append(time.monotonic())
        fast_sent.set()
        return response()

    def worker():
        return (concurrent.BudgetModel(source, gate.cancelled, gate.deadline, gate)
                if worker_kind == 'concurrent' else PacedModel(source, gate))

    monkeypatch.setattr(model_module, 'wire_messages', wire)
    monkeypatch.setattr(model_module.urllib.request, 'urlopen', send)
    with ThreadPoolExecutor(2) as pool:
        slow = pool.submit(worker().complete, [{'role': 'user', 'content': 'slow'}])
        assert slow_preparing.wait(2)
        fast = pool.submit(worker().complete, [{'role': 'user', 'content': 'fast'}])
        slow.result(timeout=3)
        fast.result(timeout=3)
    assert len(starts) == 2 and starts[1] - starts[0] >= .075


@pytest.mark.parametrize('stop', ['cancel', 'deadline'])
def test_stop_during_payload_preparation_prevents_http_send(monkeypatch, source, stop):
    cancelled = threading.Event()
    deadline = time.monotonic() + 10
    worker = concurrent.BudgetModel(source, cancelled, deadline)

    def wire(history):
        if stop == 'cancel':
            cancelled.set()
        else:
            worker.deadline = time.monotonic() - 1
        return history

    monkeypatch.setattr(model_module, 'wire_messages', wire)
    monkeypatch.setattr(model_module.urllib.request, 'urlopen',
                        lambda *a, **k: pytest.fail('sent after stop during preparation'))
    with pytest.raises(KeyboardInterrupt):
        worker.complete([{'role': 'user', 'content': 'synthetic'}])


def single_turn_dataset(tmp_path, *, two=False):
    root = dataset(tmp_path, two=two)
    episodes = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
    for episode in episodes:
        episode['turns'] = episode['turns'][:1]
    (root / 'episodes.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in episodes))
    return root


def test_429_stops_waiters_before_slow_child_cleanup(tmp_path, monkeypatch, source):
    import ama.runner as runner
    root = single_turn_dataset(tmp_path, two=True)
    calls = []
    cleanup_started = threading.Event()
    cleanup_finished = threading.Event()
    original_execute = runner.execute

    def delayed_cleanup(*args, **kwargs):
        run = original_execute(*args, **kwargs)
        # Stand in for session teardown / durable record flushing after a 429.
        if not cleanup_started.is_set():
            cleanup_started.set()
            time.sleep(.15)
            cleanup_finished.set()
        return run

    def limited(request, **kwargs):
        calls.append(time.monotonic())
        raise urllib.error.HTTPError(request.full_url, 429, 'synthetic', {}, None)

    monkeypatch.setattr(runner, 'execute', delayed_cleanup)
    monkeypatch.setattr(model_module.urllib.request, 'urlopen', limited)
    run = concurrent.execute_concurrent(root, source, concurrency=2,
        request_interval_seconds=.04, runs_root=tmp_path / 'runs')
    manifest = json.loads((run / 'manifest.json').read_text())
    assert cleanup_finished.is_set() and len(calls) == 1
    assert manifest['termination'] == 'rate_limited'
    assert manifest['stopping_category'] == 'provider_rate_limited'
    assert len((run / 'decisions.jsonl').read_text().splitlines()) == 2


@pytest.mark.parametrize('stop', ['cancel', 'deadline'])
def test_last_inflight_success_cannot_erase_stop(tmp_path, monkeypatch, stop):
    root = single_turn_dataset(tmp_path)
    started, release = threading.Event(), threading.Event()

    class Slow(FakeModel):
        def complete(self, *args, **kwargs):
            started.set()
            assert release.wait(2)
            return final()

    original_wait = concurrent.wait
    stopped = False

    def wait_once(*args, **kwargs):
        nonlocal stopped
        if not stopped:
            stopped = True
            assert started.wait(2)
            if stop == 'deadline':
                time.sleep(.04)
            release.set()
            if stop == 'cancel':
                raise KeyboardInterrupt()
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(concurrent, 'wait', wait_once)
    run = concurrent.execute_concurrent(root, FakeModel(), concurrency=1,
        model_factory=Slow, max_run_seconds=.02 if stop == 'deadline' else None,
        runs_root=tmp_path / 'runs')
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (run / 'decisions.jsonl').read_text().splitlines()]
    assert rows[0]['termination'] == 'completed'
    assert manifest['termination'] == 'interrupted'
    assert manifest['stopping_category'] == ('cancelled' if stop == 'cancel' else 'run_budget_exhausted')


def test_recovery_last_response_after_deadline_is_interrupted(tmp_path):
    root = single_turn_dataset(tmp_path)

    class Slow(FakeModel):
        def complete(self, *args, **kwargs):
            time.sleep(.04)
            return final()

    run = execute_recovering(root, FakeModel(), policy=RecoveryPolicy(),
        max_run_seconds=.02, model_factory=Slow, runs_root=tmp_path / 'runs')
    manifest = json.loads((run / 'manifest.json').read_text())
    assert manifest['termination'] == 'interrupted'
    assert manifest['stopping_category'] == 'cancelled_or_budget'
