from tests.support import REPO
import io
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import pytest

from ama.regression import progress as p
from ama.concurrent_run import execute_concurrent
from ama.model import ModelError
from tests.support.fakes import FakeModel
from tests.support.data import dataset
from tests.support.data import answer


def snapshot(**extra):
    return {'schema': 'ama-run-progress-v1', 'total': 2, 'total_turns': 4,
            'started': 2, 'finished': 1, 'completed': 1, 'active': 1,
            'execution_failed': 0, 'interrupted': 0, 'parsed_decisions': 2, **extra}


def put(root, value):
    path = root / 'run' / 'progress.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def test_only_aggregate_numbers_cross_boundary_and_missing_is_unavailable(tmp_path):
    runs = tmp_path / 'runs'
    path = put(runs, snapshot(patient='SECRET', path='/private/PATIENT', error='TOKEN'))
    output = io.StringIO()
    reporter = p.Progress(tmp_path / 'public', stream=output)
    reporter.update('inference', benchmark='mimic-cdm', total=2, total_turns=4, runs=runs)
    result = reporter.snapshot()
    assert result['benchmark'] == 'mimic-cdm'
    assert result['benchmarks'][0]['completed'] == 1
    assert result['benchmarks'][0]['counts_available'] is True
    assert not any(s in json.dumps(result) + p.summary(result) + output.getvalue() for s in ['SECRET', 'PATIENT', 'TOKEN'])
    path.unlink()
    assert reporter.snapshot()['benchmarks'][0]['counts_available'] is False
    reporter.update('scoring', benchmark='mimic-cdm')
    assert 'benchmark: mimic-cdm' in p.summary(reporter.snapshot())
    reporter.update('SECRET', benchmark='PATIENT')
    assert reporter.snapshot()['stage'] == 'scoring'


@pytest.mark.parametrize('change', [
    {'active': True}, {'started': -1}, {'completed': 3}, {'parsed_decisions': 5},
    {'active': float('nan')}, {'finished': 0}, {'total': True}, {'total_turns': '4'},
])
def test_untrusted_counts_are_strict_and_bounded(tmp_path, change):
    put(tmp_path, snapshot(**change))
    assert p.read_snapshot(tmp_path, 2, 4) is None


def test_no_symlink_fifo_oversized_or_ambiguous_snapshot(tmp_path):
    root = tmp_path / 'runs'; root.mkdir()
    secret = tmp_path / 'SECRET'; secret.mkdir()
    (secret / 'progress.json').write_text(json.dumps(snapshot()))
    (root / 'symlink').symlink_to(secret, target_is_directory=True)
    assert p.read_snapshot(root, 2, 4) is None
    path = root / 'run'; path.mkdir()
    os.mkfifo(path / 'progress.json')
    assert p.read_snapshot(root, 2, 4) is None
    (path / 'progress.json').unlink()
    (path / 'progress.json').write_bytes(b'x' * (p.LIMIT + 1))
    assert p.read_snapshot(root, 2, 4) is None
    (path / 'progress.json').write_text(json.dumps(snapshot()))
    other = root / 'other'; other.mkdir()
    (other / 'progress.json').write_text(json.dumps(snapshot()))
    assert p.read_snapshot(root, 2, 4) is None


def test_throttle_failure_is_nonfatal_and_stop_prevents_updates(tmp_path):
    clock = [0]
    calls = []
    def failure(value, stopped):
        calls.append(value)
        raise RuntimeError('SECRET provider response')
    output = io.StringIO()
    reporter = p.Progress(tmp_path, publish=failure, stream=output, clock=lambda: clock[0])
    reporter.tick()
    reporter.update('build')
    clock[0] = 59; reporter.tick()
    assert len(calls) == 1
    clock[0] = 60; reporter.tick()
    assert len(calls) == 2 and reporter.publish_failures == 2
    assert 'SECRET' not in output.getvalue()
    assert 'evaluation continues' in output.getvalue()
    reporter.__exit__(None, None, None)
    clock[0] = 120; reporter.tick()
    assert len(calls) == 2


def test_github_patch_has_output_only_and_respects_completed_or_stop():
    requests = []
    state = {'status': 'in_progress'}
    stopped = threading.Event()
    def opener(request, timeout):
        assert timeout == 5
        requests.append(request)
        return io.BytesIO(json.dumps(state).encode())
    client = p.GitHubCheck('org/repo', 123, 'SECRET', opener=opener)
    value = {'stage': 'build', 'benchmark': None, 'elapsed_seconds': 1, 'last_progress_seconds': 0, 'benchmarks': []}
    client(value, stopped)
    body = json.loads(requests[-1].data)
    assert set(body) == {'output'} and requests[-1].method == 'PATCH'
    assert 'SECRET' not in json.dumps(body)
    state['status'] = 'completed'; requests.clear(); client(value, stopped)
    assert len(requests) == 1 and requests[0].get_method() == 'GET'
    state['status'] = 'in_progress'; stopped.set(); requests.clear(); client(value, stopped)
    assert len(requests) == 1


def test_live_publisher_child_is_terminated_before_context_returns(tmp_path, monkeypatch):
    launched = threading.Event()
    real_popen = subprocess.Popen
    children = []
    def sleeping_child(command, **kwargs):
        # Real process exercises shutdown without contacting GitHub.
        assert 'SECRET' not in ' '.join(command)
        assert kwargs['env']['AMA_PROGRESS_GITHUB_TOKEN'] == 'SECRET'
        assert 'MODEL_SECRET' not in kwargs['env']
        child = real_popen([command[0], '-c', 'import time; time.sleep(60)'], **kwargs)
        children.append(child); launched.set()
        return child
    monkeypatch.setenv('MODEL_SECRET', 'not-forwarded')
    monkeypatch.setattr(p.subprocess, 'Popen', sleeping_child)
    with p.Progress(tmp_path, publish=p.ProcessCheck('org/repo', 1, 'SECRET'), stream=io.StringIO()) as reporter:
        assert launched.wait(3)
    assert not reporter.thread.is_alive()
    assert children[0].poll() is not None


def test_real_workers_report_overlap_and_invalid_output_separately(tmp_path):
    root = dataset(tmp_path, two=True)
    release = threading.Event(); entered = threading.Barrier(3)
    class Worker(FakeModel):
        def complete(self, history, tools=None):
            if not self.requests:
                entered.wait(timeout=3); assert release.wait(3)
            return super().complete(history, tools)
    result = []
    thread = threading.Thread(target=lambda: result.append(execute_concurrent(root, FakeModel(), concurrency=2,
        runs_root=tmp_path / 'runs', model_factory=lambda: Worker(answer('t1'), 'invalid output SECRET'))))
    thread.start(); entered.wait(timeout=3)
    try:
        deadline = time.monotonic() + 3
        while True:
            value = p.read_snapshot(tmp_path / 'runs', 2, 4)
            if value and value['active'] == 2: break
            assert time.monotonic() < deadline
            time.sleep(.01)
        assert value['completed'] == 0 and value['execution_failed'] == 0
    finally:
        release.set(); thread.join(timeout=5)
    assert not thread.is_alive()
    value = p.read_snapshot(tmp_path / 'runs', 2, 4)
    assert value == {'started': 2, 'finished': 2, 'completed': 2, 'active': 0,
                     'execution_failed': 0, 'interrupted': 0, 'parsed_decisions': 2}
    assert 'SECRET' not in (result[0] / 'progress.json').read_text()


def test_cancel_and_unstarted_cases_never_count_as_completed(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import ama.concurrent_run as scheduler
    clock = [0.0]
    # Replace only the scheduler's time namespace; real workers and pytest keep
    # their normal clocks. The deadline expires only after the first call begins.
    monkeypatch.setattr(scheduler, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    root = dataset(tmp_path, two=True)
    class Interrupted(FakeModel):
        def complete(self, history, tools=None):
            clock[0] = 2.0
            raise KeyboardInterrupt
    run = execute_concurrent(root, FakeModel(), concurrency=1, max_run_seconds=1, runs_root=tmp_path / 'runs',
                             model_factory=Interrupted)
    value = json.loads((run / 'progress.json').read_text())
    assert value['total'] == 2 and value['started'] == 1
    assert value['finished'] == 1 and value['active'] == 0 and value['completed'] == 0
    assert value['interrupted'] == 1 and value['parsed_decisions'] == 0


def test_model_transport_failure_is_counted_separately(tmp_path):
    root = dataset(tmp_path, two=True)
    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(ModelError('PRIVATE')))
    value = json.loads((run / 'progress.json').read_text())
    assert value['execution_failed'] == 2 and value['parsed_decisions'] == 0
    assert value['completed'] == 0  # Later stages never ran.


def test_missing_snapshot_on_older_source_and_hard_kill_are_not_fake_completion(tmp_path):
    runs = tmp_path / 'runs'; runs.mkdir()
    reporter = p.Progress(tmp_path / 'public', stream=io.StringIO())
    reporter.update('inference', benchmark='pathvqa', total=2, total_turns=4, runs=runs)
    assert reporter.snapshot()['benchmarks'][0]['counts_available'] is False
    put(runs, snapshot())
    assert reporter.snapshot()['benchmarks'][0]['counts_available'] is True
    reporter.update('finished')
    assert reporter.snapshot()['benchmarks'][0]['counts_available'] is False


def test_unwritable_telemetry_does_not_change_standard_run(tmp_path, monkeypatch):
    import ama.concurrent_run as runner
    original = runner.write_json
    def write(path, value):
        if path.name == 'progress.json': raise OSError('synthetic telemetry disk error')
        return original(path, value)
    monkeypatch.setattr(runner, 'write_json', write)
    root = dataset(tmp_path, two=True)
    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(answer('t1'), answer('t2')))
    assert json.loads((run / 'manifest.json').read_text())['termination'] == 'completed'
    assert len((run / 'decisions.jsonl').read_text().splitlines()) == 4


def test_workflow_token_is_scoped_to_trusted_coordinator_and_final_check_is_authoritative():
    text = (REPO / '.github/workflows/regression.yml').read_text()
    run_step = text.split('- name: Run isolated regression', 1)[1].split('- name:', 1)[0]
    assert 'AMA_PROGRESS_CHECK_ID: ${{ steps.head-check.outputs.check-id }}' in run_step
    assert 'AMA_PROGRESS_GITHUB_TOKEN: ${{ github.token }}' in run_step
    assert text.count('AMA_PROGRESS_GITHUB_TOKEN') == 1
    initial = text.split('id: head-check', 1)[1].split('- name:', 1)[0]
    assert 'continue-on-error: true' in initial
    final = text.split('- name: Associate final aggregate status', 1)[1]
    assert "status: 'completed'" in final and 'FINAL_JOB_STATUS' in final


def test_final_tool_cleanup_error_counts_even_with_all_decisions(tmp_path, monkeypatch):
    from ama.recorder import Recorder
    original = Recorder.finish
    def finished(self, termination):
        if 'episodes' in self.run_dir.parts:
            self.manifest['tool_status'] = 'error'
        return original(self, termination)
    monkeypatch.setattr(Recorder, 'finish', finished)
    root = dataset(tmp_path)
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(answer('t1'), answer('t2')))
    value = json.loads((run / 'progress.json').read_text())
    assert value['execution_failed'] == 1 and value['completed'] == 1 and value['parsed_decisions'] == 2
