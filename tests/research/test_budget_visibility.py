"""Budget feedback is model-visible; it does not choose findings or auto-submit."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

from ama.research.budget import Deadline
from ama.research.files import RESPONSE_LIMIT
from ama.research.session import ResearchSession
from ama.runner import execute
from tests.research.test_research import CODE, Parent, SyntheticRuntime, config, dataset
from tests.support.fakes import FakeModel, call, calls


def run_child(tmp_path, monkeypatch, child, *, child_calls, exec_calls=24, parent=None):
    import ama.research.session as module
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    ds = dataset(tmp_path / 'data')
    episode = json.loads((ds / 'episodes.jsonl').read_text())
    episode['turns'] = episode['turns'][:1]
    (ds / 'episodes.jsonl').write_text(json.dumps(episode) + '\n')
    run = execute(ds, parent or Parent(), research_config=config(child_calls=child_calls, exec_calls=exec_calls),
                  runs_root=tmp_path / 'runs')
    job = next((run / 'research').iterdir())
    trajectory = json.loads((job / 'trajectory.json').read_text())
    return run, job, trajectory


class BudgetAwareModel(FakeModel):
    """Choose the final action from received budget feedback, not test call count."""
    def complete(self, history, tools=None):
        self.requests.append((copy.deepcopy(history), copy.deepcopy(tools)))
        self.last_usage = {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}
        messages = [m for m in history if m['role'] == 'tool']
        if not messages:
            budget = json.loads(history[-1]['content'].split('Initial runtime budget: ')[1])
            assert budget['model_calls'] == {'limit': 4, 'used': 0, 'remaining': 4}
            assert budget['executions'] == {'limit': 24, 'used': 0, 'remaining': 24}
            assert budget['cleanup_reserve_seconds'] == 30
            assert 0 < budget['active_seconds_remaining'] < budget['total_seconds_remaining'] <= 900
            return calls(call('sandbox_exec', '{"wrong_argument":"deliberate schema error"}', 'argument-error'))
        feedback = json.loads(messages[-1]['content'])
        remaining = feedback['budget']['model_calls']['remaining']
        if remaining == 3:
            assert feedback['result']['error'].startswith('TypeError:')
            assert feedback['budget']['executions']['used'] == 0
            return calls(call('sandbox_write_file', json.dumps({'path': 'analysis.py', 'text': CODE}), 'write'))
        if remaining == 2:
            return calls(call('sandbox_exec', '{"command":"python3 analysis.py"}', 'exec'))
        if remaining == 1:
            assert feedback['budget']['executions']['used'] == 1
            assert feedback['result']['exit_code'] == 0
            return calls(call('research_submit', '{"path":"result.json"}', 'submit'),
                         call('sandbox_exec', '{"command":"touch MUST_NOT_EXECUTE"}', 'after-submit'))
        raise AssertionError('An extra model request was made after terminal submission')


def test_budget_feedback_enables_final_call_submission_and_preserves_error(tmp_path, monkeypatch):
    child = BudgetAwareModel()
    run, job, trajectory = run_child(tmp_path, monkeypatch, child, child_calls=4)
    assert len(child.requests) == 4
    assert (job / 'sealed/submission.json').exists()
    assert not (job / 'work/MUST_NOT_EXECUTE').exists()
    messages = [json.loads(m['content']) for m in trajectory['messages'] if m['role'] == 'tool']
    feedback = [m for m in messages if 'budget' in m]
    assert [m['budget']['model_calls']['remaining'] for m in feedback] == [3, 2, 1, 0]
    assert [m['budget']['executions']['used'] for m in feedback] == [0, 0, 1, 1]
    active = [m['budget']['active_seconds_remaining'] for m in feedback]
    assert active == sorted(active, reverse=True)
    assert feedback[0]['result']['error'].startswith('TypeError:')
    assert trajectory['tool_events'][0]['status'] == 'error'
    assert trajectory['tool_events'][-1]['error'] == 'session_terminated'
    assert feedback[-1]['result']['status'] == 'sealed'
    accounting = json.loads((run / 'manifest.json').read_text())['research']['accounting']
    assert accounting['child']['calls'] == 4
    assert accounting['child']['usage']['total_tokens'] == 48
    assert len(trajectory['model_calls']) == 4


def test_budget_visibility_does_not_auto_submit_on_exhaustion(tmp_path, monkeypatch):
    child = FakeModel(
        calls(call('sandbox_write_file', json.dumps({'path': 'analysis.py', 'text': CODE}), 'write')),
        calls(call('sandbox_exec', '{"command":"python3 analysis.py"}', 'exec')))
    parent = FakeModel(calls(call('research_run', '{"question":"Compute the mean."}', 'research')),
                       '{"answer":null,"citations":[],"reasoning_summary":"Research produced no sealed evidence."}')
    run, job, trajectory = run_child(tmp_path, monkeypatch, child, child_calls=2, parent=parent)
    assert len(child.requests) == 2
    assert (job / 'work/result.json').exists()
    assert not (job / 'sealed').exists()
    last = json.loads([m for m in trajectory['messages'] if m['role'] == 'tool'][-1]['content'])
    assert last['budget']['model_calls']['remaining'] == 0
    events = [json.loads(x) for x in (job / 'events.jsonl').read_text().splitlines()]
    assert any(e.get('category') == 'CallLimitExceeded' for e in events)
    row = json.loads((run / 'decisions.jsonl').read_text().splitlines()[0])
    assert row['decision']['answer'] is None and row['decision']['citations'] == []
    assert all(e['name'] != 'research_submit' for e in trajectory['tool_events'])


def test_batch_calls_and_execution_failures_have_current_budget(tmp_path, monkeypatch):
    child = FakeModel(calls(
        call('unknown_tool', '{}', 'unknown'),
        call('sandbox_write_file', json.dumps({'path': 'analysis.py', 'text': CODE}), 'write'),
        call('sandbox_exec', '{"command":"exit 7"}', 'nonzero'),
        call('sandbox_exec', '{"command":"python3 analysis.py"}', 'exec')),
        calls(call('research_submit', '{"path":"result.json"}', 'submit')))
    _, job, trajectory = run_child(tmp_path, monkeypatch, child, child_calls=2, exec_calls=2)
    assert (job / 'sealed/submission.json').exists()
    assert len(child.requests) == 2 and len(trajectory['model_calls']) == 2
    feedback = [json.loads(m['content']) for m in trajectory['messages'] if m['role'] == 'tool']
    assert [m['budget']['model_calls']['remaining'] for m in feedback] == [1, 1, 1, 1, 0]
    assert [m['budget']['executions']['remaining'] for m in feedback] == [2, 2, 1, 0, 0]
    assert 'unknown tool' in feedback[0]['result']['error']
    assert feedback[2]['result']['exit_code'] == 7
    assert trajectory['tool_events'][0]['status'] == 'error'


def test_feedback_remains_bounded_without_hiding_budget_or_error(tmp_path):
    provider = SimpleNamespace(episode_id='synthetic', turn_id='t1')
    session = ResearchSession(config(), provider, SimpleNamespace(run_dir=tmp_path), Deadline(900, 30))
    session.runtime = SimpleNamespace(commands=0)
    session.child = SimpleNamespace(
        history=[{'role': 'tool', 'tool_call_id': 'bad', 'content': json.dumps({'error': 'TypeError: ' + 'x' * 200000})}],
        calls=[{'duration_ms': 1}],
        tool_events=[{'name': 'synthetic', 'tool_call_id': 'bad', 'status': 'error', 'error': 'TypeError'}])
    session.snapshot('tool_result', None)
    content = session.child.history[-1]['content']
    value = json.loads(content)
    assert len(content.encode()) <= RESPONSE_LIMIT
    assert value['result_truncated'] and 'TypeError' in value['result']
    assert value['budget']['model_calls']['remaining'] == 39
    assert session.child.tool_events[0]['error'] == 'TypeError'
    assert len(session.child.calls) == 1
