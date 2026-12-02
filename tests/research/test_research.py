import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ama.agent import Agent
from ama.data import Evidence, Turn
from ama.research.config import ResearchConfig
from ama.research.context import ResearchContextProvider
from ama.research.files import SOURCE_LIMIT, read_bytes, write_bytes
from ama.research.session import ResearchSession, validate_submission
from ama.runner import execute
from ama.tools import Tool, ToolResult
from tests.support.fakes import FakeModel, call, calls
from tests.support.portable_io import portable_fixture_io


def config(**kw):
    return ResearchConfig(image='synthetic-image', model='child', model_config_path=Path('unused'),
                          data_class='synthetic', **kw)


def dataset(path):
    path.mkdir()
    (path / 'dataset.json').write_text(json.dumps({'schema': 'ama-dataset', 'name': 'synthetic', 'splits': {'test': ['case']}}))
    (path / 'instructions.txt').write_text('Compute a generic summary. Return answer as an object with mean.')
    (path / 'episodes.jsonl').write_text(json.dumps({'id': 'case', 'turns': [
        {'id': 'first', 'observation': 'Study values [2, 4, 6].', 'evidence': [{'id': 'values', 'text': '[2,4,6]'}]},
        {'id': 'later', 'observation': 'FUTURE_SENTINEL', 'evidence': [{'id': 'later-fact', 'text': 'FUTURE_VALUE'}]}]}) + '\n')
    (path / 'targets.jsonl').write_text('EVALUATOR_SENTINEL')
    return path


class SyntheticRuntime:
    instances = []

    def __init__(self, config, root, deadline, event):
        self.work = root / 'work'; self.work.mkdir()
        self.root, self.deadline, self.event = root, deadline, event
        self.closed = self.paused = False
        self.executions = []
        self.commands = 0
        self.instances.append(self)

    def start(self):
        pass

    def execute(self, command):
        assert not self.closed and not self.paused
        self.executions.append(command)
        self.commands += 1
        # Only deterministic test model commands reach this test-only runtime.
        r = subprocess.run(['bash', '-c', command], cwd=self.work, capture_output=True, text=True, timeout=3)
        return {'exit_code': r.returncode, 'output': r.stdout + r.stderr}

    def read(self, path, offset=0, limit=65536):
        raw, size = read_bytes(self.work, path.removeprefix('/work/'), offset=offset, limit=limit)
        return {'text': raw.decode(), 'size': size}

    def write(self, path, text):
        assert not self.closed and not self.paused
        write_bytes(self.work, path.removeprefix('/work/'), text.encode())
        return {'written': True}

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def close(self):
        self.closed = True


SUBMISSION = {'findings': {'mean': 4.0}, 'method': 'Executed arithmetic mean in Python.',
              'limitations': ['Synthetic three-value sample; no clinical claim.'], 'artifacts': ['analysis.py']}
CODE = "import json\nvalues = [2, 4, 6]\nresult = " + repr(SUBMISSION) + "\nresult['findings']['mean'] = sum(values)/len(values)\nopen('result.json','w').write(json.dumps(result))\n"


def child_model(repair=False):
    script = [calls(call('sandbox_write_file', json.dumps({'path': 'analysis.py', 'text': CODE}), 'write')),
              calls(call('sandbox_exec', json.dumps({'command': 'python3 analysis.py'}), 'exec'))]
    if repair:
        script += [calls(call('sandbox_write_file', json.dumps({'path': 'bad.json', 'text': '{"findings":NaN}'}), 'bad-write')),
                   calls(call('research_submit', '{"path":"bad.json"}', 'bad-submit'))]
    script += [calls(call('research_submit', '{"path":"result.json"}', 'submit'),
                     call('sandbox_exec', '{"command":"touch MUST_NOT_EXECUTE"}', 'after-submit'))]
    return FakeModel(*script)


class Parent(FakeModel):
    def complete(self, history, tools=None):
        self.requests.append((json.loads(json.dumps(history)), tools))
        research = [m for m in history if m['role'] == 'tool' and 'research:' in m.get('content', '')]
        if not research:
            return calls(call('research_run', '{"question":"Calculate mean of the released values with code."}', 'research'))
        eid = json.loads(research[0]['content'].split('\nCiteable')[0])['evidence_id']
        return {'role': 'assistant', 'content': json.dumps({'answer': {'mean': 4}, 'citations': [eid],
                'reasoning_summary': 'The executed synthetic analysis gives a mean of four. Its sample is small.'})}


@pytest.mark.parametrize('repair', [False, True])
def test_generic_delegated_coding_seal_evidence_decision(tmp_path, monkeypatch, repair):
    import ama.research.session as module
    child = child_model(repair)
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    original_open = Path.open
    def guarded(path, *args, **kw):
        assert path.name != 'targets.jsonl'
        return original_open(path, *args, **kw)
    ds = dataset(tmp_path / 'data')
    monkeypatch.setattr(Path, 'open', guarded)
    parent = Parent()
    run = execute(ds, parent, research_config=config(), runs_root=tmp_path / 'runs')
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert rows[0]['decision']['answer'] == {'mean': 4}
    assert rows[0]['output_validation']['citations'] == 'valid'
    assert rows[0]['output_validation']['strict_compliance']
    assert rows[0]['decision']['citations'][0].startswith('research:')
    jobs = list((run / 'research').iterdir()); assert len(jobs) == 1
    job = jobs[0]
    snapshot = (job / 'input' / 'context.json').read_text()
    assert 'FUTURE' not in snapshot and 'EVALUATOR' not in snapshot
    assert SyntheticRuntime.instances[-1].closed
    assert not (job / 'work' / 'MUST_NOT_EXECUTE').exists()
    assert len(child.requests) == (5 if repair else 3)
    sealed = job / 'sealed'
    identity = json.loads((sealed / 'identity.json').read_text())
    assert hashlib.sha256((sealed / 'submission.json').read_bytes()).hexdigest() == identity['submission_sha256']
    parent_history = json.loads((run / 'messages.json').read_text())['case']
    assert not any('sandbox_exec' in str(m) for m in parent_history if m['role'] == 'assistant')
    manifest = json.loads((run / 'manifest.json').read_text())
    assert manifest['research']['accounting']['child']['calls'] == len(child.requests)
    assert manifest['research']['accounting']['combined']['calls'] == len(child.requests) + len(parent.requests)
    if repair:
        assert 'submission_rejected' in (job / 'events.jsonl').read_text()


@pytest.mark.parametrize('kwargs', [{'concurrency': 2}, {'max_run_seconds': 10}, {'recovery': {}},
                                    {'resume_runs': ['old']}, {'output_contract_version': 2}])
def test_unsupported_combinations_before_model_or_dataset(tmp_path, kwargs):
    parent = FakeModel()
    with pytest.raises(ValueError, match='research v1'):
        execute(tmp_path / 'absent', parent, research_config=config(), **kwargs)
    assert not parent.requests


def test_off_does_not_import_optional_research(tmp_path):
    ds = dataset(tmp_path / 'data')
    code = """import sys
from ama.runner import execute
from tests.support.fakes import FakeModel
execute(sys.argv[1], FakeModel('{"answer":{},"citations":[],"reasoning_summary":"Test."}', '{"answer":{},"citations":[],"reasoning_summary":"Test."}'), runs_root=sys.argv[2])
assert not any(x.startswith(('ama.research', 'swerex', 'aiohttp')) for x in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=str(Path('src').resolve()) + os.pathsep + str(Path('.').resolve()))
    subprocess.run([sys.executable, '-c', code, str(ds), str(tmp_path / 'runs')], check=True, env=env)


def test_no_evidence_when_child_fails_and_parent_continues(tmp_path, monkeypatch):
    import ama.research.session as module
    child = FakeModel('I could not complete the analysis.')
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    parent = FakeModel(calls(call('research_run', '{"question":"Analyze."}', 'first')),
        calls(call('research_run', '{"question":"Try again."}', 'second')),
        '{"answer":null,"citations":[],"reasoning_summary":"Research failed; insufficient evidence."}',
        '{"answer":null,"citations":[],"reasoning_summary":"Still insufficient evidence."}')
    run = execute(dataset(tmp_path / 'data'), parent, research_config=config(), runs_root=tmp_path / 'runs')
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert rows[0]['decision']['answer'] is None
    assert not list((run / 'research').glob('*/sealed'))
    assert len(list((run / 'research').iterdir())) == 1
    assert 'research_already_attempted' in (run / 'messages.json').read_text()


def _rows(run):
    return [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]


class ShelllessRuntime(SyntheticRuntime):
    """Accept every command without a shell, so sealing needs no bash or python3."""

    def execute(self, command):
        assert not self.closed and not self.paused
        self.executions.append(command)
        self.commands += 1
        return {'exit_code': 0, 'output': ''}

    def write(self, path, text):
        assert not self.closed and not self.paused
        (self.work / path.removeprefix('/work/')).write_text(text, encoding='utf-8')
        return {'written': True}


def _sealing_child():
    summary = {'findings': {'mean': 4.0}, 'method': 'Reported the prepared summary.',
               'limitations': ['Synthetic three-value sample.'], 'artifacts': []}
    return FakeModel(calls(call('sandbox_exec', json.dumps({'command': 'true'}), 'exec')),
                     calls(call('sandbox_write_file', json.dumps({'path': 'summary.json', 'text': json.dumps(summary)}), 'write')),
                     calls(call('research_submit', '{"path":"summary.json"}', 'submit')))


def test_require_sealed_research_rejects_answers_without_a_sealed_job(tmp_path, monkeypatch):
    import ama.research.session as module
    portable_fixture_io(monkeypatch)
    monkeypatch.setattr(module, 'DockerRuntime', ShelllessRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: _sealing_child())
    reply = '{"answer":{"mean":4},"citations":[],"reasoning_summary":"Answered without research."}'
    # Off by default: a direct answer still completes.
    run = execute(dataset(tmp_path / 'off'), FakeModel(reply, reply), research_config=config(),
                  runs_root=tmp_path / 'runs-off')
    assert [r['termination'] for r in _rows(run)] == ['completed', 'completed']
    # On: the same replies are missing delegations and cannot score.
    run = execute(dataset(tmp_path / 'on'), FakeModel(reply, reply),
                  research_config=config(require_sealed_research=True), runs_root=tmp_path / 'runs-on')
    rows = _rows(run)
    assert [r['termination'] for r in rows] == ['delegation_missing'] * 2
    assert all(r['decision'] is None and 'output_validation' not in r for r in rows)
    assert all('sealed research submission' in r['error'] for r in rows)
    assert not (run / 'research').exists()
    assert json.loads((run / 'manifest.json').read_text())['termination'] == 'completed_with_errors'
    assert json.loads((run / 'messages.json').read_text())['case'][-1]['content'] == reply
    # On: a delegation that ends without a sealed submission fails the same way.
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: FakeModel('I could not complete the analysis.'))
    parent = FakeModel(calls(call('research_run', '{"question":"Analyze."}', 'job')), reply, reply)
    run = execute(dataset(tmp_path / 'failed'), parent, research_config=config(require_sealed_research=True),
                  runs_root=tmp_path / 'runs-failed')
    rows = _rows(run)
    assert rows[0]['termination'] == 'delegation_missing' and rows[0]['decision'] is None
    assert len(list((run / 'research').iterdir())) == 1


def test_require_sealed_research_accepts_a_job_sealed_earlier_in_the_episode(tmp_path, monkeypatch):
    import ama.research.session as module
    portable_fixture_io(monkeypatch)
    monkeypatch.setattr(module, 'DockerRuntime', ShelllessRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: _sealing_child())
    run = execute(dataset(tmp_path / 'data'), Parent(), research_config=config(require_sealed_research=True),
                  runs_root=tmp_path / 'runs')
    rows = _rows(run)
    assert [r['termination'] for r in rows] == ['completed', 'completed']
    assert all(r['decision']['citations'][0].startswith('research:') for r in rows)
    assert len(list((run / 'research').iterdir())) == 1


def test_bounded_files_symlinks_fifo_and_large_input(tmp_path):
    work = tmp_path / 'work'; work.mkdir()
    (work / 'big').write_bytes(b'x' * (SOURCE_LIMIT + 1))
    with pytest.raises(ValueError):
        read_bytes(work, 'big')
    (work / 'link').symlink_to('big')
    with pytest.raises(OSError):
        read_bytes(work, 'link')
    (work / 'dirlink').symlink_to(work, target_is_directory=True)
    with pytest.raises(OSError):
        read_bytes(work, 'dirlink/big')
    os.mkfifo(work / 'pipe')
    with pytest.raises(ValueError):
        read_bytes(work, 'pipe')
    for path in ('../big', '/etc/passwd', 'a//b', 'a/./b'):
        with pytest.raises(ValueError):
            read_bytes(work, path)
    from ama.research.config import InputFile
    data = b'1,2,3\n' * 1_000_000
    source = tmp_path / 'cohort.csv'; source.write_bytes(data)
    provider = ResearchContextProvider('ep', tmp_path, [InputFile(name='cohort.csv', path=source.resolve(),
                                          sha256=hashlib.sha256(data).hexdigest())])
    provider.release(Turn(id='t1', evidence=[]))
    identity = provider.materialize(tmp_path / 'input')
    assert identity['files']['cohort/cohort.csv'] == hashlib.sha256(data).hexdigest()
    assert (tmp_path / 'input/cohort/cohort.csv').stat().st_size > SOURCE_LIMIT


@pytest.mark.parametrize('mutation', [lambda x: x.update(findings={'number': float('nan')}),
    lambda x: x.update(artifacts=['../escape']), lambda x: x.update(limitations=[]),
    lambda x: x.update(findings={}), lambda x: x.update(extra='unexpected')])
def test_invalid_submission(mutation):
    value = dict(SUBMISSION); mutation(value)
    with pytest.raises(ValueError):
        validate_submission(json.dumps(value).encode())


def test_diagnostic_results_and_chat_turn_binding(tmp_path):
    provider = ResearchContextProvider('e', tmp_path, [])
    provider.release(Turn(id='one', evidence=[Evidence(id='first', text='released')]))
    provider.diagnostic_result('diagnostic', ToolResult('approved text', evidence_ids=['derived']))
    provider.materialize(tmp_path / 'input')
    data = json.loads((tmp_path / 'input/context.json').read_text())
    assert data['turn_id'] == 'one'
    assert data['released'][-1]['text'] == 'approved text'


def test_real_chat_followup_does_not_release_next_turn(tmp_path, monkeypatch):
    import ama.research.session as module
    child = child_model()
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    parent = FakeModel('I can research this.', calls(call('research_run', '{"question":"Compute the mean."}', 'job')),
                       'The research mean is four.', 'Now I can see the later observation.')
    inputs = iter(['Please do the research.', '/next', '/quit'])
    run = execute(dataset(tmp_path / 'data'), parent, mode='chat', episode_ids=['case'],
                  input_fn=lambda _: next(inputs), research_config=config(), runs_root=tmp_path / 'runs')
    snapshot = next((run / 'research').glob('*/input/context.json')).read_text()
    assert 'FUTURE' not in snapshot and json.loads(snapshot)['turn_id'] == 'first'
    assert 'FUTURE_SENTINEL' in json.dumps(parent.requests[-1][0])
    assert len(list((run / 'research').iterdir())) == 1


def test_cross_episode_research_citation_stays_invalid(tmp_path, monkeypatch):
    import ama.research.session as module
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child_model())
    ds = dataset(tmp_path / 'data')
    first = json.loads((ds / 'episodes.jsonl').read_text()); first['turns'] = first['turns'][:1]
    second = dict(first, id='other')
    (ds / 'episodes.jsonl').write_text(json.dumps(first)+'\n'+json.dumps(second)+'\n')
    class CrossParent(Parent):
        previous = None
        def complete(self, history, tools=None):
            if self.previous and not any(m['role']=='tool' for m in history):
                self.requests.append((history,tools))
                return {'role':'assistant','content':self.previous}
            result = super().complete(history,tools)
            if result.get('content'):
                self.previous = result['content']
            return result
    run = execute(ds, CrossParent(), research_config=config(), runs_root=tmp_path / 'runs')
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert rows[0]['output_validation']['citations']=='valid'
    assert rows[1]['output_validation']['citations']=='invalid'
    assert rows[1]['decision']['answer']=={'mean':4}  # v3 recoverable-answer behavior stays intact.


def test_no_code_submit_rejected_and_teardown_failure_no_evidence(tmp_path, monkeypatch):
    import ama.research.session as module
    class FailingClose(SyntheticRuntime):
        failed = False
        def close(self):
            if self.paused and not self.failed:
                self.failed=True
                raise RuntimeError('synthetic teardown failure')
            super().close()
    for index, (runtime, child) in enumerate([
        (SyntheticRuntime, FakeModel(calls(call('research_submit', '{"path":"result.json"}', 'early')), 'Unable.')),
        (FailingClose, FakeModel(*list(child_model().replies), 'Unable.')),
    ]):
        monkeypatch.setattr(module, 'DockerRuntime', runtime)
        monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
        parent = FakeModel(calls(call('research_run', '{"question":"Compute."}', 'job')),
            '{"answer":null,"citations":[],"reasoning_summary":"No validated research."}',
            '{"answer":null,"citations":[],"reasoning_summary":"No validated research."}')
        run=execute(dataset(tmp_path/f'data{index}'),parent,research_config=config(),runs_root=tmp_path/'runs')
        assert not list((run/'research').glob('*/sealed'))
        job=next((run/'research').iterdir())
        assert 'Citeable evidence IDs' not in (run/'messages.json').read_text()
        if index==0:
            assert 'execute analysis successfully' in (job/'trajectory.json').read_text()


def test_parent_deadline_restores_timeout_and_stops_ambiguous_transport():
    import threading
    from ama.research.budget import Deadline, DeadlineModel
    model=FakeModel('one','two')
    model.timeout=60
    first=DeadlineModel(model,Deadline(31,30))
    assert first.complete([{'role':'user','content':'one'}])['content']=='one'
    assert model.timeout==60
    second=DeadlineModel(model,Deadline(900,30))
    assert second.timeout==60
    gate=threading.Event()
    class Slow(FakeModel):
        def complete(self,*a,**kw):
            gate.wait(1)
            return {'role':'assistant','content':'late'}
    slow=Slow(); deadline=Deadline(.05,0)
    wrapper=DeadlineModel(slow,deadline)
    from ama.model import ModelError
    try:
        with pytest.raises(ModelError,match='no replay'):
            wrapper.complete([])
        with pytest.raises(ModelError,match='stopped'):
            wrapper.complete([])
    finally:
        gate.set()


def test_successful_non_citable_diagnostic_is_released(tmp_path):
    from ama.research.session import ObservedTool
    provider=ResearchContextProvider('e',tmp_path,[])
    seen=[]
    class Custom(Tool):
        def invoke_call(self,args,call_id):
            seen.append(call_id)
            return ToolResult('successful approved diagnostic text')
    original=Custom('diag','Diagnostic',{},lambda:None)
    ObservedTool(original,provider).invoke_call('{}','original-call-id')
    assert seen==['original-call-id']
    assert provider.released[-1]['text']=='successful approved diagnostic text'
    assert provider.released[-1]['evidence_ids']==[]


def test_network_creation_timeout_and_expired_deadline_still_cleanup(tmp_path,monkeypatch):
    import ama.research.runtime as module
    from ama.research.budget import Deadline
    from types import SimpleNamespace
    requests=[]
    def fake_docker(*args,**kw):
        requests.append(args)
        if args[:2]==('image','inspect'):
            return SimpleNamespace(stdout='[{"Id":"sha256:synthetic"}]',stderr='',returncode=0)
        if args[:2]==('network','create'):
            raise TimeoutError('daemon created network before CLI timeout')
        return SimpleNamespace(stdout='',stderr='',returncode=0)
    monkeypatch.setattr(module,'docker',fake_docker)
    monkeypatch.setattr(module,'engine_identity',lambda **kw:{})
    root=tmp_path/'runtime';root.mkdir();(root/'input').mkdir()
    runtime=module.DockerRuntime(config(),root,Deadline(900,30),lambda *a,**kw:None)
    with pytest.raises(TimeoutError):runtime.start()
    assert ('network','rm',runtime.network) in requests
    assert runtime.closed
    root=tmp_path/'expired';root.mkdir();(root/'input').mkdir()
    events=[]
    runtime=module.DockerRuntime(config(),root,Deadline(.01,0),lambda kind,**kw:events.append(kind))
    runtime.run_attempted=runtime.network_created=True
    runtime.deadline.end=time.monotonic()-1
    runtime.close()
    assert ('rm','-f',runtime.name) in requests
    assert ('rm','-f',runtime.firewall_name) in requests
    assert ('network','rm',runtime.network) in requests
    assert 'deadline_overrun_cleanup' in events


def test_staging_checks_deadline_per_chunk(tmp_path):
    from ama.research.files import stage_file
    source=tmp_path/'source';source.write_bytes(b'x'*300000)
    calls=[]
    def check():
        calls.append(True)
        if len(calls)==4:
            raise TimeoutError('setup deadline')
    with pytest.raises(TimeoutError,match='setup deadline'):
        stage_file(source.resolve(),tmp_path/'copy',max_bytes=500000,check_deadline=check)
    assert (tmp_path/'copy').stat().st_size==2*65536


def test_slow_diagnostic_stops_batch_research_models_and_later_episodes(tmp_path,monkeypatch):
    import threading
    import ama.research.session as module
    from ama.research.budget import Deadline
    gate, finished = threading.Event(), threading.Event()
    controllers, invoked = [], []
    class ShortEpisode(module.EpisodeResearch):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.deadline=Deadline(.1,0)
            controllers.append(self)
    class SlowDiagnostic(Tool):
        def invoke_call(self,arguments,call_id):
            invoked.append(call_id)
            gate.wait(2)
            finished.set()
            return ToolResult('LATE_DIAGNOSTIC_RESULT',evidence_ids=['late-evidence'])
    monkeypatch.setattr(module,'EpisodeResearch',ShortEpisode)
    monkeypatch.setattr('ama.runner.load_tools',lambda *a,**kw:[SlowDiagnostic('diagnostic','Read diagnostic',{},lambda:None)])
    def forbidden(*a,**kw):
        raise AssertionError('Research/model construction after ambiguous tool timeout')
    monkeypatch.setattr(module,'DockerRuntime',forbidden)
    monkeypatch.setattr(module.Model,'from_config',forbidden)
    ds=dataset(tmp_path/'data')
    first=json.loads((ds/'episodes.jsonl').read_text());first['turns']=first['turns'][:1]
    (ds/'episodes.jsonl').write_text(json.dumps(first)+'\n'+json.dumps(dict(first,id='second'))+'\n')
    parent=FakeModel(calls(call('diagnostic','{}','slow-id'),
                           call('research_run','{"question":"Must not start."}','blocked-research')),
                     'Must not request another model reply.')
    try:
        run=execute(ds,parent,research_config=config(),runs_root=tmp_path/'runs')
        rows=[json.loads(x) for x in (run/'decisions.jsonl').read_text().splitlines()]
        assert rows[0]['termination']=='ambiguous_tool_timeout'
        assert rows[0]['diagnostic_outcome']=='unknown'
        assert rows[0]['diagnostic_usage_status']=='unknown'
        assert rows[1]['termination']=='not_executed'
        assert rows[1]['error']=='ambiguous_tool_timeout'
        assert len(parent.requests)==1 and invoked==['slow-id']
        assert len(controllers)==1 and controllers[0].session is None
        assert not (run/'research').exists()
        messages=(run/'messages.json').read_text()
        assert 'session_terminated' in messages and 'blocked-research' in messages
        assert 'LATE_DIAGNOSTIC' not in messages
        assert controllers[0].run('Still forbidden.').status=='error'
    finally:
        gate.set()
        assert finished.wait(1)
    assert 'late-evidence' not in controllers[0].provider.ids
    assert all('LATE_DIAGNOSTIC' not in str(row) for row in controllers[0].provider.released)
    assert 'late-evidence' not in (run/'messages.json').read_text()
    assert json.loads((run/'manifest.json').read_text())['research']['accounting']['ambiguous_diagnostic_calls']==1


def test_timely_diagnostic_with_deadline_preserves_id_and_release(tmp_path):
    from ama.research.session import EpisodeResearch
    class Recorder:
        def event(self,*a,**kw):
            raise AssertionError('normal diagnostic should not log a timeout')
    owner=EpisodeResearch(config(),tmp_path,'e',Recorder(),'run')
    owner.provider.release(Turn(id='t1',evidence=[]))
    received=[]
    class Diagnostic(Tool):
        def invoke_call(self,arguments,call_id):
            received.append((arguments,call_id))
            return ToolResult('Successful result',evidence_ids=['diagnostic-evidence'])
    original=Diagnostic('diagnostic','Read diagnostic',{},lambda:None)
    result=owner.compose([original])[0].invoke_call('{}','preserved-call-id')
    assert result.status=='ok' and received==[('{}','preserved-call-id')]
    assert owner.provider.ids=={'diagnostic-evidence'}
    assert owner.provider.released[-1]['text']=='Successful result'
    assert not owner.should_stop()


@pytest.mark.parametrize('change',['corrupt','stale','image','engine','policy','failed_check'])
def test_invalid_isolation_receipt_prevents_every_model_call(tmp_path,monkeypatch,change):
    import ama.research.runtime as module
    from types import SimpleNamespace
    image='sha256:synthetic-image'
    engine={'ID':'synthetic-engine'}
    monkeypatch.setattr(module,'docker',lambda *a,**kw:SimpleNamespace(stdout=json.dumps([{'Id':image}]),returncode=0,stderr=''))
    monkeypatch.setattr(module,'engine_identity',lambda **kw:engine)
    value={'schema':'ama-research-isolation-v1','created_at':time.time(),'image_id':image,
           'engine':engine,'policy_sha256':module.policy_identity(),
           'checks':dict.fromkeys(['host_gateway','nas','dgx','other_case','external','proxy','seal','oom','timeout'],True)}
    if change=='stale':value['created_at']-=90000
    if change=='image':value['image_id']='different'
    if change=='engine':value['engine']={'ID':'different'}
    if change=='policy':value['policy_sha256']='different'
    if change=='failed_check':value['checks']['host_gateway']=False
    receipt=tmp_path/'receipt.json';receipt.write_text('not json' if change=='corrupt' else json.dumps(value))
    cfg=ResearchConfig(image=image,model='child',model_config_path=Path('never-read'),isolation_receipt=receipt,data_class='private')
    parent=FakeModel()
    with pytest.raises(ValueError):
        execute(tmp_path/'dataset-never-loaded',parent,research_config=cfg,runs_root=tmp_path/'runs')
    assert not parent.requests and not (tmp_path/'runs').exists()
