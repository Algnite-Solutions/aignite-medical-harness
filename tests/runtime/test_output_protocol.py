"""Output protocol identity and runtime binding survive orchestration and scoring."""
import hashlib
import json

import pytest

from ama.cli import _eval_run
from ama.concurrent_run import execute_concurrent
from ama.recovery_run import RecoveryPolicy, execute_recovering
from ama.runner import execute
from tests.support.fakes import FakeModel
from tests.support.data import dataset


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('scheduling', ['serial', 'concurrent', 'recovery'])
def test_protocol_version_prompt_hashes_and_eval_follow_every_worker(tmp_path, version, scheduling):
    root = dataset(tmp_path, two=True)
    def response(turn):
        value = {'answer': None, 'citations': [], 'reasoning_summary': 'No supported conclusion.'}
        if version == 2:
            value['turn_id'] = turn
        return json.dumps(value)
    workers = []
    def factory():
        model = FakeModel(response('t1'), response('t2'))
        workers.append(model)
        return model
    kwargs = {'runs_root': tmp_path/'runs', 'output_contract_version': version}
    if scheduling == 'serial':
        model = FakeModel(response('t1'), response('t2'), response('t1'), response('t2'))
        workers.append(model)
        run = execute(root, model, **kwargs)
    elif scheduling == 'concurrent':
        run = execute_concurrent(root, FakeModel(), concurrency=2, model_factory=factory, **kwargs)
    else:
        run = execute_recovering(root, FakeModel(), policy=RecoveryPolicy(), max_run_seconds=3,
                                 model_factory=factory, **kwargs)
    manifest = json.loads((run/'manifest.json').read_text())
    assert manifest['output_contract_version'] == version
    protocol = manifest['output_protocol']
    assert protocol['version'] == version
    assert protocol['turn_id_binding'] == ('runtime_current_observation' if version == 3 else 'model_validated')
    system = workers[0].requests[0][0][0]['content']
    assert protocol['prompt_sha256']['system_prompt'] == hashlib.sha256(system.encode()).hexdigest()
    for worker in workers:
        assert all(request[0][0]['content'] == system for request in worker.requests)
    for relative in manifest.get('child_runs', {}).values():
        child = json.loads((run/relative/'manifest.json').read_text())
        assert child['output_contract_version'] == version and child['output_protocol'] == protocol
    rows = [json.loads(line) for line in (run/'decisions.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and all(r['termination'] == 'completed' for r in rows)
    assert all(r['decision']['turn_id'] == r['turn_id'] for r in rows)
    assert all(r['output_validation']['strict_compliance'] for r in rows)
    assert _eval_run(run) == 0
    quality = json.loads((run/'metrics.json').read_text())['scored']['aggregate']['output_quality']
    assert quality['contract_version'] == version
    assert quality['recoverable_answer']['value'] == 1
    assert quality['strict_output_compliance']['value'] == 1


def test_concurrent_parent_rejects_child_protocol_drift(tmp_path, monkeypatch):
    from ama import runner
    root = dataset(tmp_path)
    original = runner.execute
    def drifted(*args, **kwargs):
        child = original(*args, **kwargs)
        path = child/'manifest.json'; manifest = json.loads(path.read_text())
        manifest['output_contract_version'] = 2
        path.write_text(json.dumps(manifest))
        return child
    monkeypatch.setattr(runner, 'execute', drifted)
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path/'runs',
                             model_factory=lambda:FakeModel('{"answer":null}', '{"answer":null}'))
    manifest = json.loads((run/'manifest.json').read_text())
    rows = [json.loads(line) for line in (run/'decisions.jsonl').read_text().splitlines()]
    assert manifest['termination'] == 'completed_with_errors'
    assert all(r['decision'] is None and r['error'] == 'worker_incomplete' for r in rows)
    assert manifest['child_runs'] == {}
