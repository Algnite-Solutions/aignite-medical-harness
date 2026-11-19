import importlib.util
import json
from pathlib import Path
import socket
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('restore_after', Path(__file__).parents[1] / 'scripts/restore_gpus_after_experiment.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_stale_exit_and_partial_progress_do_not_trigger(tmp_path):
    (tmp_path / 'exit.json').write_text('{"code": 0}')
    progress = {'status': 'running', 'expected_cases': 720, 'completed_cases': 312}
    (tmp_path / 'progress.json').write_text(json.dumps(progress))
    assert not module.complete(tmp_path)
    progress.update(status='completed')
    (tmp_path / 'progress.json').write_text(json.dumps(progress))
    assert not module.complete(tmp_path)
    progress.update(completed_cases=720)
    (tmp_path / 'progress.json').write_text(json.dumps(progress))
    assert module.complete(tmp_path)
    (tmp_path / 'exit.json').write_text('{"code": 1}')
    assert not module.complete(tmp_path)


def test_ui_activity_nested_and_in_between_requests():
    assert module.active_ui({'active_ids': ['abc'], 'runs': []})
    assert module.active_ui({'sessions': [{'busy': True, 'status': 'idle'}]})
    assert module.active_ui({'runs': [{'status': 'preparing'}]})
    assert not module.active_ui({'active': None, 'runs': [{'status': 'completed'}]})


def test_absent_ui_is_distinct_from_uncertain_ui():
    with patch.object(socket, 'create_connection', side_effect=ConnectionRefusedError()):
        assert module.ui_state(7860)['status'] == 'no_listener'
    with patch.object(socket, 'create_connection', side_effect=TimeoutError()):
        assert module.ui_state(7860)['status'] == 'uncertain'


def test_real_batch_blocks_remote_mutation(tmp_path):
    with patch('ama.web_replicas.actual_batch_hosts', return_value={'h20'}), \
         patch.object(module.subprocess, 'check_output', return_value='python runner.py --execute'), \
         patch.object(module, 'ui_state', side_effect=AssertionError('batch blocks before UI')):
        assert module.check_local(tmp_path, ['h20', 'l20'], [7860])['status'] == 'actual_batch'


def test_wait_for_supervisor_own_restore_to_avoid_double_start(tmp_path):
    with patch.object(module.subprocess, 'check_output',
                      return_value=f'python /run/runner.py --root {tmp_path} --supervise'), \
         patch.object(module, 'ui_state', side_effect=AssertionError('must wait')):
        assert module.check_local(tmp_path, ['h20'], [7860], tmp_path)['status'] == 'experiment_supervisor_finishing'
