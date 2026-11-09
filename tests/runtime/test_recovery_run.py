import json
import threading
import time

import pytest

from ama.model import ModelError
from ama.recovery_run import RecoveryPolicy, RequestGate, execute_recovering, retry_after_seconds
from tests.support.fakes import FakeModel
from tests.support.data import dataset


def reply(turn):
    return json.dumps({'turn_id': turn, 'answer': None, 'citations': [], 'reasoning_summary': 'Unavailable.'})


def policy(**kwargs):
    return RecoveryPolicy(cooldown_seconds=.001, max_cooldown_seconds=.01,
                          max_episode_attempts=3, **kwargs)


def test_retry_after_seconds_and_http_date_never_shortened():
    assert retry_after_seconds('120') == 120
    assert retry_after_seconds('Wed, 21 Oct 2015 07:28:00 GMT', now=1445412420) == 60
    assert retry_after_seconds('invalid') == retry_after_seconds(None) == 0


def test_actual_pacing_and_budget_cancellation():
    gate = RequestGate(.04, time.monotonic()+1, threading.Event())
    times=[]
    for _ in range(3):
        gate.acquire();times.append(time.monotonic())
    assert all(b-a >= .035 for a,b in zip(times,times[1:]))
    gate = RequestGate(1, time.monotonic()+.01, threading.Event())
    gate.acquire()
    with pytest.raises(KeyboardInterrupt):
        gate.acquire()


def test_fresh_episode_recovery_preserves_all_calls_and_errors(tmp_path):
    root=dataset(tmp_path)
    models=[]
    responses=[FakeModel(ModelError('limited', http_status=429, rate_limit_headers={'retry-after':'.002'})),
               FakeModel(reply('t1'),reply('t2'))]
    def factory():
        value=responses.pop(0);models.append(value);return value
    run=execute_recovering(root,FakeModel(),policy=policy(),max_run_seconds=2,
                           runs_root=tmp_path/'runs',model_factory=factory)
    manifest=json.loads((run/'manifest.json').read_text())
    rows=[json.loads(x) for x in (run/'decisions.jsonl').read_text().splitlines()]
    events=[json.loads(x) for x in (run/'diagnostics.jsonl').read_text().splitlines()]
    assert len(models)==2 and all(len(m.requests[0][0])==2 for m in models)
    assert manifest['termination']=='completed' and manifest['total_episode_attempts']==2
    assert manifest['first_attempt_completed_episodes']==0 and manifest['recovered_episodes']==1
    assert sum(r['model_calls'] for r in rows)==3
    assert sum(e['kind']=='model_call' for e in events)==3
    assert sum(e.get('http_status')==429 for e in events)==1
    assert all(r['termination']=='completed' for r in rows)
    assert len((run/'attempts.jsonl').read_text().splitlines())==2


def test_bounded_persistent_rate_limit_keeps_unexecuted_denominator(tmp_path):
    root=dataset(tmp_path,two=True);created=[]
    def factory():
        created.append(1);return FakeModel(ModelError('limited',http_status=429))
    run=execute_recovering(root,FakeModel(),policy=policy(max_rate_limit_recoveries=1),max_run_seconds=2,
                           runs_root=tmp_path/'runs',model_factory=factory)
    manifest=json.loads((run/'manifest.json').read_text())
    rows=[json.loads(x) for x in (run/'decisions.jsonl').read_text().splitlines()]
    assert len(created)==2 and manifest['stopping_category']=='provider_recovery_exhausted'
    assert len(rows)==4 and sum(r['model_calls'] for r in rows)==2
    assert any(r['termination']=='not_executed' for r in rows)


def test_resume_completed_episodes_without_requests_and_reject_config_drift(tmp_path):
    root=dataset(tmp_path)
    first=execute_recovering(root,FakeModel(),policy=policy(),max_run_seconds=2,
        runs_root=tmp_path/'a',model_factory=lambda:FakeModel(reply('t1'),reply('t2')))
    old={p.name:p.read_bytes() for p in first.iterdir() if p.is_file()}
    second=execute_recovering(root,FakeModel(),policy=policy(),max_run_seconds=2,
        runs_root=tmp_path/'b',resume_runs=[first],model_factory=lambda:pytest.fail('re-requested success'))
    manifest=json.loads((second/'manifest.json').read_text())
    assert manifest['imported_model_calls']==2 and manifest['termination']=='completed'
    assert old=={p.name:p.read_bytes() for p in first.iterdir() if p.is_file()}
    other=FakeModel();other.config={'model':'other'}
    with pytest.raises(ValueError,match='fingerprint'):
        execute_recovering(root,other,policy=policy(),max_run_seconds=2,
            runs_root=tmp_path/'c',resume_runs=[first])


@pytest.mark.parametrize('change', ['different_entrypoint', 'same_path_bytes', 'imported_helper'])
def test_resume_rejects_changed_tool_implementation_before_any_model_request(tmp_path, monkeypatch, change):
    root = dataset(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    tool = tmp_path / 'tools_a.py'
    helper = tmp_path / 'recovery_tool_helper.py'; helper.write_text('VALUE = 1\n')
    tool.write_text('from recovery_tool_helper import VALUE\nTOOLS = []\n')
    first = execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
        tools_path=tool, runs_root=tmp_path/'a', model_factory=lambda: FakeModel(reply('t1'), reply('t2')))
    if change == 'different_entrypoint':
        tool = tmp_path / 'tools_b.py'; tool.write_text('TOOLS = []\n')
    elif change == 'same_path_bytes':
        tool.write_text('TOOLS = [] # different implementation\n')
    else:
        helper.write_text('VALUE = 2\n')
    with pytest.raises(ValueError, match='fingerprint'):
        execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
            tools_path=tool, runs_root=tmp_path/'b', resume_runs=[first],
            model_factory=lambda: pytest.fail('must reject before model request'))


def test_unchanged_local_tools_allow_zero_request_resume(tmp_path):
    root = dataset(tmp_path); tool = tmp_path / 'tools.py'; tool.write_text('TOOLS = []\n')
    first = execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
        tools_path=tool, runs_root=tmp_path/'a', model_factory=lambda: FakeModel(reply('t1'), reply('t2')))
    second = execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
        tools_path=tool, runs_root=tmp_path/'b', resume_runs=[first],
        model_factory=lambda: pytest.fail('unchanged completed episode must not be requested'))
    assert json.loads((second / 'manifest.json').read_text())['imported_model_calls'] == 2


def test_dynamic_user_tool_dependencies_cannot_claim_safe_recovery(tmp_path):
    root = dataset(tmp_path); tool = tmp_path / 'dynamic.py'
    tool.write_text("import importlib\nmath = importlib.import_module('math')\nTOOLS = []\n")
    with pytest.raises(ValueError, match='dynamic local tool dependencies'):
        execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
                           tools_path=tool, runs_root=tmp_path/'a')


def test_normal_multiepisode_run_keeps_dynamic_tool_loading(tmp_path):
    from ama.runner import execute
    root = dataset(tmp_path, two=True); tool = tmp_path / 'dynamic.py'
    tool.write_text("import importlib\nmath = importlib.import_module('math')\nTOOLS = []\n")
    run = execute(root, FakeModel(reply('t1'), reply('t2'), reply('t1'), reply('t2')),
                  tools_path=tool, runs_root=tmp_path / 'runs')
    assert json.loads((run / 'manifest.json').read_text())['termination'] == 'completed'


def test_invalid_decision_not_retried_and_cancelled_child_stops_scheduling(tmp_path):
    root=dataset(tmp_path,two=True);created=[]
    def factory():
        created.append(1);return FakeModel(KeyboardInterrupt())
    run=execute_recovering(root,FakeModel(),policy=policy(),max_run_seconds=2,
        runs_root=tmp_path/'a',model_factory=factory)
    assert len(created)==1 and json.loads((run/'manifest.json').read_text())['termination']=='interrupted'
    created=[]
    def invalid():
        created.append(1);return FakeModel('not json', 'not json')
    run=execute_recovering(root,FakeModel(),policy=policy(),max_run_seconds=2,
        runs_root=tmp_path/'b',model_factory=invalid)
    assert len(created)==2


def test_recovery_rejects_parent_and_child_output_version_drift(tmp_path):
    root = dataset(tmp_path)
    first = execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
        runs_root=tmp_path/'a', model_factory=lambda:FakeModel(reply('t1'),reply('t2')))
    path = first/'manifest.json'; manifest = json.loads(path.read_text())
    assert manifest['output_contract_version'] == 3
    original = path.read_bytes()
    manifest['output_contract_version'] = 2
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='output protocol mismatch'):
        execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
            runs_root=tmp_path/'b', resume_runs=[first],
            model_factory=lambda:pytest.fail('cross-version resume called model'))
    path.write_bytes(original)
    manifest = json.loads(path.read_text())
    child = first/next(iter(manifest['child_runs'].values()))/'manifest.json'
    value=json.loads(child.read_text());value['output_contract_version']=2;child.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='attempt output protocol mismatch'):
        execute_recovering(root, FakeModel(), policy=policy(), max_run_seconds=2,
            runs_root=tmp_path/'c', resume_runs=[first],
            model_factory=lambda:pytest.fail('cross-version child called model'))
