import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location('gpu_idle_guard', Path(__file__).parents[1]/'scripts/gpu_idle_guard.py')
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_full_thirty_minutes_required():
    policy = guard.IdleWindow()
    for second in range(0, 1800, 15):
        assert not policy.update(second, zero=True)
    assert policy.update(1800, zero=True)


def test_one_busy_gpu_resets_whole_machine_window():
    policy = guard.IdleWindow()
    for second in range(0, 1790, 15):
        assert not policy.update(second, zero=True)
    assert not policy.update(1790, zero=False)
    assert not policy.update(1800, zero=True)
    assert not policy.update(1815, zero=True)
    assert policy.since == 1800


def test_real_task_blocks_start_even_with_zero_utilization():
    policy = guard.IdleWindow(threshold=30)
    for second in (0, 15, 30, 45, 60):
        assert not policy.update(second, zero=True, busy=True)
    assert policy.since is None


def test_existing_occupancy_never_starts_duplicate():
    policy = guard.IdleWindow(threshold=30)
    for second in (0, 15, 30, 45):
        assert not policy.update(second, zero=True, occupied=True)


def test_unobserved_gap_does_not_count_as_continuous_idle():
    policy = guard.IdleWindow(threshold=60, maximum_gap=30)
    assert not policy.update(0, zero=True)
    assert not policy.update(15, zero=True)
    assert not policy.update(1000, zero=True)
    assert policy.since == 1000


def test_failed_sample_reset_starts_new_window():
    policy = guard.IdleWindow(threshold=30)
    assert not policy.update(0, zero=True)
    assert not policy.update(15, zero=True)
    policy.reset()
    assert not policy.update(30, zero=True)
    assert not policy.update(45, zero=True)
    assert policy.update(60, zero=True)


def test_process_descendants_exclude_unrelated_jobs():
    rows = {1: {'parent': 0}, 2: {'parent': 1}, 3: {'parent': 2}, 9: {'parent': 0}}
    assert guard.descendants({1}, rows) == {1, 2, 3}


def test_unreadable_gpu_process_metrics_are_not_empty():
    import pytest
    assert guard.compute_pids('') == set()
    assert guard.compute_pids('12\n 34\n') == {12, 34}
    with pytest.raises(ValueError):
        guard.compute_pids('N/A\n')


def test_occupancy_requires_exact_program_argument():
    rows = {1: {'args': [b'python', guard.SCRIPT.encode()], 'state': 'S'},
            2: {'args': [b'python', (guard.SCRIPT+'.other').encode()], 'state': 'S'},
            3: {'args': [b'python', guard.SCRIPT.encode()], 'state': 'Z'}}
    assert guard.occupancy(rows) == {1}


def test_running_guard_yields_only_occupancy_to_real_request(tmp_path, monkeypatch):
    import json
    rows = {1: {'args': [b'python', guard.SCRIPT.encode()], 'state': 'S'}}
    monkeypatch.setattr(guard, 'processes', lambda: rows)
    monkeypatch.setattr(guard, 'snapshot', lambda *_: {
        'busy': True, 'zero': False, 'occupancy_pids': [1], 'reasons': ['model_requests']})
    signaled = []
    def stop(_, roots):
        signaled.extend(roots)
        guard.STOP.set()
        return {'remaining_after_grace': []}
    monkeypatch.setattr(guard, 'stop_occupancy', stop)
    try:
        guard.run({'workflow': 'test', 'poll_seconds': 15}, tmp_path)
        assert signaled == [1]
        assert json.loads((tmp_path/'status.json').read_text())['status'] == 'yielding_to_actual_task'
    finally:
        guard.STOP.clear()
