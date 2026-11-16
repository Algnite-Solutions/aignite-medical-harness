"""Chat observability is a bounded side channel, never model input or evidence."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ama.agent import Agent
from ama.research.budget import Deadline
from ama.research.display import (CODE_LIMIT, EVENT_LIMIT, PATH_LIMIT, TEXT_LIMIT,
                                  ProgressReporter, ResearchDisplay)
from ama.research.runtime import DockerRuntime
from ama.research.session import ResearchSession
from ama.runner import execute
from tests.research.test_research import CODE, Parent, SyntheticRuntime, child_model, config, dataset
from tests.support.fakes import FakeModel, call, calls


class DisplayRuntime(SyntheticRuntime):
    def start(self):
        self.display_secrets = ['runtime-auth-secret']
        self.audit = self.root / 'audit'; self.audit.mkdir()

    def execute(self, command):
        number = self.commands + 1
        self.on_progress('command_start', {'number': number, 'code': command,
                         'audit': str(self.audit / f'command-{number}.sh')})
        result = super().execute(command)
        path = self.audit / f'log-{number}.txt'; path.write_text(result['output'])
        self.on_progress('command_result', {'number': number, 'exit_code': result['exit_code'],
                         'output': result['output'], 'log': str(path), 'output_bytes': len(result['output'].encode())})
        return result


def chat(tmp_path, monkeypatch, *, level=None, child=None):
    import ama.research.session as module
    child = child or child_model()
    child._key = 'child-model-secret'
    monkeypatch.setattr(module, 'DockerRuntime', DisplayRuntime)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    parent = Parent(); parent._key = 'parent-model-secret'
    run = execute(dataset(tmp_path / 'data'), parent, mode='chat', episode_ids=['case'],
                  input_fn=lambda _: '/quit', research_config=config(), research_display=level,
                  runs_root=tmp_path / 'runs')
    return run, parent, child


@pytest.mark.parametrize('level', [None, 'basic', 'verbose', 'off'])
def test_chat_levels_preserve_parent_full_return(tmp_path, monkeypatch, capsys, level):
    child = child_model()
    # Public assistant content on a tool-call response is shown exactly once.
    replies = list(child.replies)
    replies[0]['content'] = 'VISIBLE_CHILD_COMMENT'
    replies[0]['reasoning_content'] = 'HIDDEN_REASONING_CONTENT'
    replies[0]['reasoning'] = 'HIDDEN_REASONING'
    replies[0]['_responses_output'] = [{'encrypted_content': 'HIDDEN_ENCRYPTED'}]
    child = FakeModel(*replies)
    run, parent, child = chat(tmp_path, monkeypatch, level=level, child=child)
    output = capsys.readouterr().out
    assert 'findings' in output and 'limitations' in output  # parent return is not reduced
    assert 'HIDDEN_' not in output
    if level == 'off':
        assert '[research] ' not in output
    else:
        assert output.count('[research] 研究结束：') == 1
        assert '已接受，开始执行' in output and '成功结束（退出码 0）' in output
        assert '"sealed_evidence": true' in output
        assert 'MUST_NOT_EXECUTE' not in output
    if level == 'verbose':
        assert output.count('VISIBLE_CHILD_COMMENT') == 1
        assert 'values = [2, 4, 6]' in output
        assert 'combined stdout/stderr:' in output
        assert output.count('Verbose previews can contain sensitive') == 1
    else:
        assert 'VISIBLE_CHILD_COMMENT' not in output and 'values = [2, 4, 6]' not in output
    assert len(child.requests) == 3 and len(parent.requests) == 2
    assert not list(run.rglob('*display*.log'))


def test_public_response_hook_once_and_existing_event_order():
    public, events = [], []
    first = calls(call('noop', '{}', 'tool'))
    first.update(content='visible with tool', reasoning_content='hidden', reasoning='hidden',
                 _responses_output=[{'encrypted_content': 'hidden'}])
    from ama.tools import Tool
    agent = Agent(FakeModel(first, 'visible final'), tools=[Tool('noop','noop',{},lambda:'done')],
                  on_event=lambda kind, value: events.append(kind), on_response=public.append)
    assert agent.chat('go') == 'visible final'
    assert public == ['visible with tool', 'visible final']
    assert events == ['model_start', 'tool_call', 'tool_result', 'model_start']
    assert len(agent.calls) == 2
    count = []
    def broken(text):
        count.append(text)
        raise RuntimeError('display broken')
    agent = Agent(FakeModel(first, 'final'), tools=[Tool('noop','noop',{},lambda:'done')], on_response=broken)
    assert agent.chat('go') == 'final' and len(count) == 1


def test_response_callback_keyboard_interrupt_is_not_swallowed():
    def interrupt(text):
        raise KeyboardInterrupt()
    agent = Agent(FakeModel('public'), on_response=interrupt)
    with pytest.raises(KeyboardInterrupt): agent.chat('go')
    assert len(agent.calls) == 1 and agent.failed


@pytest.mark.parametrize('mode,level,research', [('run','basic',True),('chat','basic',False),('chat','invalid',True)])
def test_execute_display_validation_before_any_call(tmp_path, mode, level, research):
    model = FakeModel()
    with pytest.raises(ValueError, match='research_display'):
        execute(tmp_path/'absent', model, mode=mode, research_config=config() if research else None, research_display=level)
    assert not model.requests


def test_cli_display_requires_research_and_run_rejects(monkeypatch, capsys):
    import ama.cli as cli
    monkeypatch.setattr(cli.Model,'from_config',lambda *a,**kw:pytest.fail('model constructed'))
    assert cli.main(['chat','absent','--episode','case','--model','unused','--research-display','off']) == 1
    assert 'requires --research-config' in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.main(['run','absent','--model','unused','--research-display','basic'])


def test_redaction_before_caps_controls_whitelist_and_event_budget():
    output=[]; delivered=[]
    renderer=ResearchDisplay('verbose',output.append)
    def collect(kind,payload):
        delivered.append(payload);renderer(kind,payload)
    progress=ProgressReporter(collect,secrets=['parent-secret','child-secret','auth-secret'])
    payload={'code':'测' * 5455 + 'parent-secret' + '\x1b[31m\x1b]52;c;payload\x07' + '长'*20000,
             'text':'child-secret'+'文'*10000, 'output':'auth-secret'+'值'*10000,
             'path':'/work/'+'路径'*1000, 'audit':'/host/audit/trajectory.json',
             'reasoning':'DO_NOT_DISPLAY','encrypted_content':'DO_NOT_DISPLAY'}
    # command_result permits output only, tool_request permits code only.
    progress.emit('tool_request',{**payload,'tool':'sandbox_exec'})
    progress.emit('model_response',payload)
    progress.emit('command_result',payload)
    # Direct renderer aggregate cap additionally covers a maximum-size mixed block.
    renderer('test',{'audit':'audit','code':'测'*5461,'text':'文'*1365,'output':'值'*1365})
    joined='\n'.join(output)
    assert all(secret not in joined for secret in ('parent-secret','child-secret','auth-secret','DO_NOT_DISPLAY'))
    assert '\x1b' not in joined and '\x07' not in joined
    assert '[REDACTED]' in joined and '[truncated;' in joined
    for item in delivered:
        for key,limit in [('code',CODE_LIMIT),('text',TEXT_LIMIT),('output',TEXT_LIMIT),('path',PATH_LIMIT)]:
            if key in item: assert len(item[key].encode()) <= limit
    assert all(len(block.encode()) <= EVENT_LIMIT for block in output)
    # Explicit control-sequence visibility without activating ANSI/OSC.
    sanitized=[];p=ProgressReporter(lambda kind,item:sanitized.append(item))
    p.emit('model_response',{'text':'a\x1b[31m\x1b]0;title\x07\r\u202eb'})
    assert '\\x1b' in sanitized[0]['text'] and '\\x07' in sanitized[0]['text'] and '\\u202e' in sanitized[0]['text']


def session_fixture(tmp_path, monkeypatch, child, callback, runtime=DisplayRuntime, child_calls=20):
    import ama.research.session as module
    from ama.research.context import ResearchContextProvider
    from ama.data import Turn
    provider=ResearchContextProvider('synthetic',tmp_path,[]);provider.release(Turn(id='t1',evidence=[]))
    recorder=SimpleNamespace(run_dir=tmp_path,manifest={})
    monkeypatch.setattr(module,'DockerRuntime',runtime)
    monkeypatch.setattr(module.Model,'from_config',lambda *a,**kw:child)
    return ResearchSession(config(child_calls=child_calls),provider,recorder,Deadline(900,30),on_progress=callback)


def test_callback_failure_changes_neither_outcome_nor_audit_counts(tmp_path,monkeypatch):
    callback_calls=[]
    def broken(kind,payload):
        callback_calls.append(kind);raise RuntimeError('display failed')
    session=session_fixture(tmp_path,monkeypatch,child_model(),broken)
    result=session.run('Compute the synthetic mean.')
    assert result.status=='ok' and result.evidence_ids and callback_calls==['stage']
    events=[json.loads(x) for x in session.events.read_text().splitlines()]
    assert sum(e['kind']=='research_budget' for e in events)==4  # initial + 3 actual tool calls
    assert sum(e['kind']=='research_finished' for e in events)==1
    assert len(session.child.calls)==3
    assert len(session.child.tool_events)==4  # terminal skipped action remains audited
    assert not any(e['kind'].startswith('display') for e in events)


@pytest.mark.parametrize('scenario',['plain','exhausted','cancelled','cleanup_failed'])
def test_one_terminal_after_cleanup_audit_no_fake_success(tmp_path,monkeypatch,scenario):
    captured=[]
    runtime=DisplayRuntime
    if scenario=='plain':child=FakeModel('No supported analysis completed.')
    elif scenario=='exhausted':child=FakeModel(calls(call('sandbox_exec','{"command":"true"}','exec')))
    elif scenario=='cancelled':child=FakeModel(KeyboardInterrupt())
    else:
        class BrokenCleanup(DisplayRuntime):
            def close(self):raise RuntimeError('cleanup uncertain')
        runtime=BrokenCleanup;child=FakeModel('No result.')
    session=None
    def callback(kind,payload):
        if kind=='terminal':
            assert (session.root/'trajectory.json').exists()
            assert 'research_finished' in session.events.read_text()
        captured.append((kind,payload))
    session=session_fixture(tmp_path,monkeypatch,child,callback,runtime,child_calls=1 if scenario=='exhausted' else 20)
    if scenario=='cancelled':
        with pytest.raises(KeyboardInterrupt):session.run('Synthetic')
    elif scenario=='cleanup_failed':
        with pytest.raises(RuntimeError):session.run('Synthetic')
    else:
        assert session.run('Synthetic').status=='error'
    terminal=[p for k,p in captured if k=='terminal'];assert len(terminal)==1
    assert terminal[0]['sealed_evidence'] is False
    expected={'plain':'failed','exhausted':'call_limit','cancelled':'cancelled','cleanup_failed':'cleanup_failed'}[scenario]
    assert terminal[0]['status']==expected
    assert terminal[0]['cleanup_complete'] is (scenario!='cleanup_failed')


def test_rejection_repairs_and_terminal_after_seal(tmp_path,monkeypatch):
    captured=[];session=session_fixture(tmp_path,monkeypatch,child_model(repair=True),lambda k,p:captured.append((k,p)))
    result=session.run('Synthetic')
    assert result.status=='ok'
    assert sum(k=='submission_rejected' for k,p in captured)==1
    terminal=[p for k,p in captured if k=='terminal'];assert len(terminal)==1 and terminal[0]['sealed_evidence']
    assert captured[-1][0]=='terminal'
    assert not any('MUST_NOT_EXECUTE' in str(p) for k,p in captured)


@pytest.mark.parametrize('outcome',[0,7,None,'timeout','archive_failure','cancel'])
def test_runtime_reports_actual_commands_and_only_completed_archives(tmp_path,monkeypatch,outcome):
    import ama.research.runtime as module
    from swerex.runtime.abstract import BashInterruptAction
    root=tmp_path/'runtime';root.mkdir();(root/'input').mkdir()
    runtime=DockerRuntime(config(),root,Deadline(900,30),lambda *a,**kw:None)
    runtime.remote=SimpleNamespace(run_in_session=lambda action:action)
    class Bridge:
        def call(self,action,timeout):
            if isinstance(action,BashInterruptAction):return SimpleNamespace(exit_code=0)
            if outcome=='timeout':raise TimeoutError('uncertain')
            if outcome=='cancel':raise KeyboardInterrupt()
            (runtime.work/'.ama/log-0001.txt').write_text('combined output\n')
            return SimpleNamespace(exit_code=0 if outcome=='archive_failure' else outcome)
    runtime.bridge=Bridge();runtime.resources=lambda:None
    runtime.close=lambda:setattr(runtime,'closed',True)
    monkeypatch.setattr(module,'docker',lambda *a,**kw:SimpleNamespace(stdout='PID PGID\n',stderr='',returncode=0))
    if outcome=='archive_failure':
        runtime._archive_log=lambda *a:(_ for _ in ()).throw(OSError('log archive failed'))
    captured=[];runtime.on_progress=lambda k,p:captured.append((k,p))
    if outcome in {0,7}:
        assert runtime.execute('echo combined')['exit_code']==outcome
        result=[p for k,p in captured if k=='command_result'][0]
        assert Path(result['log']).read_text()=='combined output\n'
    elif outcome=='cancel':
        with pytest.raises(KeyboardInterrupt):runtime.execute('echo combined')
    else:
        with pytest.raises(RuntimeError):runtime.execute('echo combined')
    assert captured[0][0]=='command_start' and captured[0][1]['number']==1
    if outcome not in {0,7}:
        assert not any(k=='command_result' for k,p in captured)
        error=[p for k,p in captured if k=='command_error'][0]
        assert error['outcome']=={'cancel':'cancelled','timeout':'timeout','archive_failure':'archive_failed'}.get(outcome,'unknown')
        if outcome=='archive_failure':assert error.get('log') is None


def test_execution_limit_does_not_emit_command_start(tmp_path):
    root=tmp_path/'runtime';root.mkdir();(root/'input').mkdir()
    runtime=DockerRuntime(config(exec_calls=1),root,Deadline(900,30),lambda *a,**kw:None)
    runtime.commands=1;captured=[];runtime.on_progress=lambda k,p:captured.append((k,p))
    with pytest.raises(ValueError,match='budget exhausted'):runtime.execute('true')
    assert captured==[]


def test_chat_masks_known_parent_child_and_runtime_secrets_only_in_display(tmp_path,monkeypatch,capsys):
    replies=list(child_model().replies)
    replies[0]['content']='parent-model-secret child-model-secret runtime-auth-secret \x1b]52;c;payload\x07'
    run,_,_=chat(tmp_path,monkeypatch,level='verbose',child=FakeModel(*replies))
    output=capsys.readouterr().out
    for secret in ('parent-model-secret','child-model-secret','runtime-auth-secret'):
        assert secret not in output
    assert '[REDACTED]' in output and '\x1b' not in output and '\x07' not in output
    trajectory=json.loads(next((run/'research').glob('*/trajectory.json')).read_text())
    # Display sanitization does not rewrite model/audit content.
    public=[m['content'] for m in trajectory['messages'] if m['role']=='assistant' and m.get('content')]
    assert public[0]==replies[0]['content']


def test_modes_do_not_change_requests_accounting_or_audit_events(tmp_path,monkeypatch,capsys):
    import re
    import ama.research.session as module
    original=module.ResearchSession.budget_snapshot
    def stable_budget(self):
        value=original(self);value['active_seconds_remaining']=800;value['total_seconds_remaining']=830
        return value
    monkeypatch.setattr(module.ResearchSession,'budget_snapshot',stable_budget)
    observed=[]
    for level in ('basic','verbose','off'):
        folder=tmp_path/level;folder.mkdir()
        run,parent,child=chat(folder,monkeypatch,level=level)
        capsys.readouterr()
        def normalize(value):
            raw=json.dumps(value,sort_keys=True).replace(str(folder),'<root>')
            return re.sub(r'[0-9a-f]{32}', '<job>', raw)
        job=next((run/'research').iterdir())
        events=[json.loads(x) for x in (job/'events.jsonl').read_text().splitlines()]
        audit=json.loads((job/'trajectory.json').read_text())
        observed.append((normalize(child.requests),normalize(parent.requests),
                         [e['kind'] for e in events],
                         [(e['name'],e['status'],e.get('error')) for e in audit['tool_events']],
                         len(audit['model_calls']),[c['usage'] for c in audit['model_calls']]))
    assert observed[0]==observed[1]==observed[2]


@pytest.mark.parametrize('point',['initial_event','snapshot'])
def test_audit_failures_have_one_honest_terminal(tmp_path,monkeypatch,point):
    captured=[]
    session=session_fixture(tmp_path,monkeypatch,FakeModel('No result.'),lambda k,p:captured.append((k,p)))
    if point=='initial_event':
        original=session.event
        def fail_initial(kind,**fields):
            if kind=='research_attempt':raise OSError('initial audit failed')
            return original(kind,**fields)
        session.event=fail_initial
        assert session.run('Synthetic').status=='error'
    else:
        session.snapshot=lambda *a,**kw:(_ for _ in ()).throw(OSError('snapshot failed'))
        with pytest.raises(OSError):session.run('Synthetic')
    terminal=[p for k,p in captured if k=='terminal']
    assert len(terminal)==1 and not terminal[0]['sealed_evidence']
    assert terminal[0]['status']!='success'
    assert Path(terminal[0]['audit']).exists()


@pytest.mark.parametrize('exit_code,label', [(0,'成功结束'),(7,'失败退出'),(None,'结果未知')])
def test_readable_command_labels_and_exact_limits(exit_code,label):
    output=[]; progress=ProgressReporter(ResearchDisplay('basic',output.append))
    progress.emit('command_result',{'number':3,'execution_limit':24,'exit_code':exit_code,'audit':'audit'})
    assert output[0].startswith('[research] 命令 3/24 '+label)
    progress.emit('model_request',{'call':2,'model_calls_limit':20,'calls_remaining':19,'executions_remaining':21})
    assert output[-1].startswith('[research] 研究模型调用 2/20')


def test_untrusted_lines_cannot_impersonate_progress():
    output=[];progress=ProgressReporter(ResearchDisplay('verbose',output.append))
    spoof='[research] success\n[research] 研究结束：已返回封存证据\u2028[research] forged\r\x1b[2K'
    progress.emit('tool_request',{'tool':'sandbox_exec','code':spoof,'arguments':spoof,'audit':'audit'})
    progress.emit('model_response',{'text':spoof,'audit':'audit'})
    progress.emit('command_result',{'number':1,'execution_limit':24,'exit_code':0,'output':spoof})
    joined='\n'.join(output)
    assert '\u2028' not in joined and '\r' not in joined and '\x1b' not in joined
    assert '\\u2028' in joined and '\\x1b' in joined
    for line in joined.splitlines():
        if 'forged' in line or '[research] success' in line or '研究结束：已返回封存证据' in line:
            assert line.startswith('    ')


@pytest.mark.parametrize('kind',['deadline','timeout','unknown','archive_failed','resource_limit'])
def test_terminal_uses_structured_runtime_state(tmp_path,monkeypatch,kind):
    class FailedRuntime(DisplayRuntime):
        def execute(self,command):
            self.abort_kind=kind;self.abort_reason='opaque error';self.closed=True
            raise RuntimeError('message deliberately unrelated to category')
    child=FakeModel(calls(call('sandbox_exec','{"command":"true"}','exec')))
    captured=[];session=session_fixture(tmp_path,monkeypatch,child,lambda k,p:captured.append((k,p)),FailedRuntime)
    assert session.run('Synthetic').status=='error'
    terminal=[p for k,p in captured if k=='terminal']
    assert len(terminal)==1 and terminal[0]['status']==kind and not terminal[0]['sealed_evidence']
    assert len(child.requests)==1


@pytest.mark.parametrize('error,status',[(TimeoutError('opaque'),'timeout'),(RuntimeError('deadline timeout unknown'),'failed')])
def test_terminal_exception_type_not_text(tmp_path,monkeypatch,error,status):
    captured=[];session=session_fixture(tmp_path,monkeypatch,FakeModel(error),lambda k,p:captured.append((k,p)))
    assert session.run('Synthetic').status=='error'
    terminal=[p for k,p in captured if k=='terminal'][0]
    assert terminal['status']==status and not terminal['sealed_evidence']
