"""Synthetic protocol contracts, transport and integration with the real Agent loop."""
import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import socket
import threading
import time

from PIL import Image
import pytest

from ama.agent import Agent
from ama.cli import _eval_run
from ama.data import load_dataset
from ama.model import ModelError
from ama.remote_tools.client import ClientConfig, RemoteClient
from ama.remote_tools.data import Registration, RegisteredData, ToolSession, _write_store
from ama.remote_tools.protocol import (PROTOCOL, CallResponse, EvidenceRequest, ImageContent, RemoteError,
                                       canonical, schema_digest, tool_specs)
from ama.remote_tools.service import ToolService, ToolsHTTPServer
from ama.regression.inputs import digest
from ama.runner import execute
from ama.tools import Tool, ToolResult
from fakes import FakeModel, call, calls, decision


PARAMETERS = {'type': 'object', 'properties': {'mode': {'type': 'string'},
              'count': {'type': 'integer', 'minimum': 1}}, 'additionalProperties': False}


def png(color):
    stream = BytesIO()
    Image.new('RGB', (2, 2), color).save(stream, format='PNG')
    return stream.getvalue()


class FixtureSession(ToolSession):
    def __init__(self, episode_id, work_directory):
        self.episode_id, self.directory = episode_id, work_directory
        self.images = {}
        self.count = 0
        self.closed = False
        self.fail_release = False
        self.tools = [Tool('read', 'Synthetic contract tool, tests only', PARAMETERS, self.read)]

    def release(self, turn_id, evidence_ids, images):
        self.images.update(images)
        if self.fail_release:
            self.count += 10
            raise ValueError('PRIVATE partially mutated backend')

    def read(self, mode='ok', count=1):
        self.count += count
        text = json.dumps({'episode': self.episode_id, 'count': self.count})
        if mode == 'raise':
            raise ValueError('PRIVATE tool internals')
        if mode == 'structured_error':
            return {'error': 'PRIVATE upstream error'}
        if mode == 'partial':
            return ToolResult(text, evidence_ids=['tool-data'], status='partial', error='one_backend_failed')
        if mode == 'error':
            return ToolResult('failed', status='error', error='backend_failed')
        if mode == 'too_long':
            return ToolResult('x' * (2 * 1024 * 1024 + 1), evidence_ids=['must-not-release'])
        if mode == 'contradictory':
            return ToolResult(text, status='ok', error='must_not_pass')
        if mode in {'image', 'no_image_id'}:
            return ToolResult(text, images=[self.images['image-1']],
                              evidence_ids=['image-output'] if mode == 'image' else [])
        if mode == 'future_image':
            return ToolResult(text, images=[self.directory.parent.parent / 'dataset/artifacts/future.png'], evidence_ids=['future'])
        if mode == 'slow':
            time.sleep(0.1)
        return ToolResult(text, evidence_ids=['tool-data'])

    def close(self):
        self.closed = True


class FixtureAdapter:
    name = 'test-only'
    version = 'test-only-v1'
    image_tools = True

    def definitions(self, data):
        return tool_specs(FixtureSession('definition', None).tools)

    def open(self, data, episode_id, work_directory):
        data.case(episode_id)
        return FixtureSession(episode_id, work_directory)


class DirectClient(RemoteClient):
    """Same wire serialization/models, deterministic dispatch without a socket."""
    def __init__(self, config, service):
        super().__init__(config)
        self.service, self.requests = service, []

    def request(self, method, path, payload=None):
        self.requests.append((method, path, deepcopy(payload)))
        _, response = self.service.dispatch(method, path, json.loads(json.dumps(payload)) if payload is not None else {},
                    authorization='Bearer synthetic-token', protocol=PROTOCOL)
        return json.loads(json.dumps(response))


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv('AMA_TEST_TOOLS_TOKEN', 'synthetic-token')
    dataset = tmp_path / 'dataset'
    (dataset / 'artifacts').mkdir(parents=True)
    (dataset / 'artifacts/first.png').write_bytes(png('red'))
    (dataset / 'artifacts/future.png').write_bytes(png('blue'))
    episodes = []
    for eid in ('case-A', 'case-B'):
        episodes.append({'id': eid, 'turns': [
            {'id': 't1', 'evidence': [{'id': 'hpi', 'text': 'synthetic presentation'},
                                   {'id': 'image-1', 'file': 'artifacts/first.png'}]},
            {'id': 't2', 'evidence': [{'id': 'later', 'text': 'synthetic later observation'},
                                   {'id': 'image-2', 'file': 'artifacts/future.png'}]}]})
    (dataset/'dataset.json').write_text(json.dumps({'schema': 'ama-dataset', 'name': 'synthetic', 'splits': {'test': ['case-A','case-B']}}))
    (dataset/'episodes.jsonl').write_text(''.join(json.dumps(ep)+'\n' for ep in episodes))
    (dataset/'instructions.txt').write_text('Synthetic caption task.')
    (dataset/'targets.jsonl').write_text(''.join(json.dumps({'id': ep['id'], 'turns': {
        t['id']: {'answer': {'caption': 'synthetic'}} for t in ep['turns']}})+'\n' for ep in episodes))
    (dataset/'eval.json').write_text('{"scorer":"rocov2"}')
    turns = []
    for ep in episodes:
        for ordinal, turn in enumerate(ep['turns']):
            policy = [{'id': ev['id'], **({'sha256': digest(dataset/ev['file'])} if ev.get('file') else {})}
                      for ev in turn['evidence']]
            turns.append((ep['id'], ordinal, turn['id'], json.dumps(policy)))
    registered = tmp_path/'registered'
    registered.mkdir()
    _write_store(registered, {'case-A': {'counter': 0}, 'case-B': {'counter': 0}}, [], turns)
    specs = FixtureAdapter().definitions(None)
    r = Registration.model_validate({'schema': 'ama-tools-registration-v1', 'adapter': 'test-only',
          'adapter_version': 'test-only-v1', 'data_version': 'synthetic-v1', 'source_lock_sha256': '1'*64,
          'input_lock_sha256': '2'*64, 'tool_lock_sha256': '3'*64, 'source_files': {},
          'database_sha256': digest(registered/'data.sqlite3'), 'tool_schema_sha256': schema_digest(specs),
          'episodes': 2, 'turns': 4})
    (registered/'registration.json').write_text(json.dumps(r.model_dump(by_alias=True)))
    data = RegisteredData(registered, digest(registered/'registration.json'), adapters={'test-only': FixtureAdapter})
    service = ToolService(data, code_version='synthetic-code', environment_id='candidate-test',
                          token_env='AMA_TEST_TOOLS_TOKEN', work_directory=tmp_path/'server-work')
    cfg = ClientConfig.model_validate({'schema': 'ama-tools-client-v1', 'base_url': 'http://127.0.0.1:1',
          'token_env': 'AMA_TEST_TOOLS_TOKEN', 'code_version': 'synthetic-code', 'environment_id': 'candidate-test',
          'data': data.identity().model_dump(), 'tool_schema_sha256': schema_digest(specs)})
    client = DirectClient(cfg, service)
    yield dataset, data, service, client
    service.close()


def test_actual_identity_schema_and_no_hidden_reads(environment, monkeypatch, tmp_path):
    dataset, data, service, client = environment
    original = Path.open
    def guard(p, *a, **kw):
        assert p.name not in {'targets.jsonl', 'eval.json', 'provenance.jsonl'}
        return original(p, *a, **kw)
    monkeypatch.setattr(Path, 'open', guard)
    info = client.info()
    assert info.data == data.identity() and [t.name for t in info.tools] == ['read']
    with client.session('case-A', tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0], dataset)
        result = session.tools[0].invoke_call('{"count":2}', 'actual-model-call')
        assert json.loads(result.text) == {'episode': 'case-A', 'count': 2}
        assert result.status == 'ok'
    assert not service.sessions
    assert client.events[-1]['kind'] == 'remote_cleanup'
    call_event = next(e for e in client.events if e['kind']=='remote_call')
    assert (call_event['episode_id'],call_event['turn_id'],call_event['call_id'])==('case-A','t1','actual-model-call')


@pytest.mark.parametrize('field,value', [('protocol','future-v2'), ('code_version','wrong'),
    ('environment_id','shared-wrong'), ('tool_schema_sha256','0'*64)])
def test_info_mismatch_blocks_before_create(environment, tmp_path, monkeypatch, field, value):
    _,_,service,client=environment
    original=client.request
    def request(method,path,payload=None):
        result=original(method,path,payload)
        if path=='/v1/info': result[field]=value
        return result
    monkeypatch.setattr(client,'request',request)
    with pytest.raises(ValueError):
        with client.session('case-A',tmp_path/'cache'): pass
    assert not service.sessions and not any(p=='/v1/sessions' for _,p,_ in client.requests)
    assert client.events[-1]['status']=='error'


@pytest.mark.parametrize('field', ['version','registration_sha256','database_sha256','source_lock_sha256','input_lock_sha256','adapter_version'])
def test_every_data_identity_field_is_compared(environment,tmp_path,monkeypatch,field):
    _,_,_,client=environment;original=client.request
    def request(method,path,payload=None):
        value=original(method,path,payload)
        if path=='/v1/info': value['data'][field]='0'*64 if 'sha256' in field else 'wrong'
        return value
    monkeypatch.setattr(client,'request',request)
    with pytest.raises(RemoteError,match='data_identity_mismatch'):
        with client.session('case-A',tmp_path/'cache'):pass


def test_schema_set_must_match_actual_backend(environment,tmp_path):
    _,data,service,client=environment
    original=data.adapter.open
    def drift(*args):
        value=original(*args);value.tools[0].name='different';return value
    data.adapter.open=drift
    with pytest.raises(RemoteError,match='tool_schema_mismatch'):
        with client.session('case-A',tmp_path/'cache'):pass
    assert not service.sessions and not list(service.work_directory.iterdir())


def test_auth_protocol_unknown_tools_and_sessions_fail_closed(environment):
    _,_,service,_=environment
    for auth,protocol,error in [('Bearer wrong',PROTOCOL,'unauthorized'),('Bearer synthetic-token','v2','protocol_mismatch')]:
        with pytest.raises(RemoteError,match=error):
            service.dispatch('GET','/v1/info',{},authorization=auth,protocol=protocol)
    with pytest.raises(RemoteError,match='endpoint_unknown'):
        service.dispatch('GET','/v1/not-a-tool',{},authorization='Bearer synthetic-token',protocol=PROTOCOL)


@pytest.mark.parametrize('args', [{'count':'2'},{'count':True},{'count':0},{'extra':'value'}])
def test_json_schema_is_checked_before_backend_execution(environment,tmp_path,args):
    dataset,_,service,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        result=session.call('invalid-args','read',args)
        assert result.status=='error' and result.error=='arguments_invalid'
        assert service.sessions[session.session_id].backend.count==0


@pytest.mark.parametrize('mode,status', [('partial','partial'),('error','error'),('structured_error','error'),
    ('raise','error'),('contradictory','error'),('too_long','error')])
def test_explicit_tool_outcomes_are_not_hidden_by_http_200(environment,tmp_path,mode,status):
    dataset,_,_,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        result=session.call('test-call','read',{'mode':mode})
        assert result.status==status and result.error
        if status=='error':assert result.evidence_ids==[] and result.images==[]


def test_duplicate_call_id_never_executes_twice(environment,tmp_path):
    dataset,_,service,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        session.call('same-id','read',{})
        with pytest.raises(RemoteError,match='call_duplicate'):
            session.call('same-id','read',{})
        assert service.sessions[session.session_id].backend.count==1
    assert not service.sessions


def test_cross_case_state_and_database_are_isolated(environment,tmp_path):
    dataset,data,service,client=environment
    turns=load_dataset(dataset).episodes
    before=digest(data.directory/'data.sqlite3')
    with client.session('case-A',tmp_path/'cache-a') as a, client.session('case-B',tmp_path/'cache-b') as b:
        a.release(turns[0].turns[0],dataset);b.release(turns[1].turns[0],dataset)
        assert json.loads(a.call('same-model-id','read',{'count':3}).text)['count']==3
        assert json.loads(b.call('same-model-id','read',{}).text)=={'episode':'case-B','count':1}
    assert before==digest(data.directory/'data.sqlite3') and not service.sessions


def test_future_turn_and_wrong_image_hash_are_rejected(environment,tmp_path):
    dataset,_,service,client=environment;ep=load_dataset(dataset).episodes[0]
    with client.session('case-A',tmp_path/'cache') as session:
        with pytest.raises(RemoteError,match='evidence_not_released'):session.call('before-turn','read',{})
    with client.session('case-A',tmp_path/'future') as session:
        with pytest.raises(RemoteError,match='turn_not_next'):session.release(ep.turns[1],dataset)
    with client.session('case-A',tmp_path/'wrong') as session:
        raw=(dataset/'artifacts/future.png').read_bytes()
        image=ImageContent(evidence_id='image-1',media_type='image/png',sha256=digest(dataset/'artifacts/future.png'),data_base64=base64.b64encode(raw).decode())
        with pytest.raises(RemoteError,match='evidence_identity_mismatch'):
            session._post('evidence',EvidenceRequest(turn_id='t1',evidence_ids=['hpi','image-1'],images=[image]).model_dump())
    assert not service.sessions


def test_partial_release_failure_invalidates_session(environment,tmp_path):
    dataset,_,service,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        backend=service.sessions[session.session_id].backend;backend.fail_release=True
        with pytest.raises(ValueError):session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        assert backend.closed and session.session_id not in service.sessions
    assert not list(service.work_directory.iterdir())


def test_images_cross_wire_as_bounded_content_and_survive_session_cleanup(environment,tmp_path):
    dataset,_,service,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        result=session.call('image-id','read',{'mode':'image'})
        path=Path(result.images[0]);assert path.read_bytes()==(dataset/'artifacts/first.png').read_bytes()
        assert 'server-work' not in str(path)
    assert path.exists() and not service.sessions and not list(service.work_directory.iterdir())


@pytest.mark.parametrize('mode', ['future_image','no_image_id'])
def test_unreleased_or_unidentifiable_images_do_not_escape(environment,tmp_path,mode):
    dataset,_,_,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        result=session.call('invalid-image','read',{'mode':mode})
        assert result.status=='error' and result.images==[] and result.evidence_ids==[]


def test_call_response_pairing_and_contradictory_status(environment,tmp_path,monkeypatch):
    dataset,_,_,client=environment;original=client.request
    def request(method,path,payload=None):
        result=original(method,path,payload)
        if path.endswith('/calls'):result['call_id']='wrong-call'
        return result
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        monkeypatch.setattr(client,'request',request)
        with pytest.raises(RemoteError,match='response_pair_mismatch'):session.call('right-call','read',{})
    with pytest.raises(ValueError):
        CallResponse(session_id='s',call_id='c',tool='read',status='ok',error='failed')


def test_ttl_expiry_and_delete_are_real_cleanup(environment,tmp_path):
    dataset,_,service,client=environment
    now=[0.0];service.clock=lambda:now[0]
    with client.session('case-A',tmp_path/'cache') as session:
        backend=service.sessions[session.session_id].backend
        now[0]=service.ttl_seconds+1
        assert service.reap()==1 and backend.closed
        assert not service.sessions and not list(service.work_directory.iterdir())
        with pytest.raises(RemoteError,match='session_unknown'):session.call('expired','read',{})


def saved(path,name):
    return [json.loads(line) for line in (path/name).read_text().splitlines()]


def test_execute_remote_failure_retains_decision_scoring_and_paired_history(environment,tmp_path):
    dataset,_,service,client=environment
    model=FakeModel(calls(call('read','{"mode":"partial"}','real-model-id')),
                    decision('t1',{'caption':'synthetic'},['hpi','tool-data']),
                    decision('t2',{'caption':'synthetic'},['later']))
    run=execute(dataset,model,episode_ids=['case-A'],runs_root=tmp_path/'runs',remote_tools=client)
    rows=saved(run,'decisions.jsonl');manifest=json.loads((run/'manifest.json').read_text())
    assert manifest['termination']=='completed_with_errors' and manifest['tool_status']=='error'
    assert rows[0]['termination']=='completed' and rows[0]['decision']['answer']=={'caption':'synthetic'}
    assert rows[0]['tool_failures']==1 and rows[0]['tool_status']=='error'
    assert _eval_run(run)==0  # medical scoring remains independently available
    history=json.loads((run/'messages.json').read_text())['case-A']
    messages=[m for m in history if m['role']=='tool']
    assert messages[0]['tool_call_id']=='real-model-id' and 'partial' in messages[0]['content']
    events=saved(run,'diagnostics.jsonl')
    assert any(e['kind']=='remote_evidence' and e['turn_id']=='t2' for e in events)
    assert not service.sessions and not list(service.work_directory.iterdir())


def test_same_client_second_run_does_not_inherit_first_failures(environment,tmp_path):
    dataset,_,_,client=environment
    def model(mode):
        return FakeModel(calls(call('read',json.dumps({'mode':mode}),'same-id')),
                         decision('t1',{'caption':'synthetic'},['hpi']),decision('t2',{'caption':'synthetic'},['later']))
    first=execute(dataset,model('error'),episode_ids=['case-A'],runs_root=tmp_path/'runs',remote_tools=client)
    first_sids={e.get('session_id') for e in saved(first,'diagnostics.jsonl') if e.get('session_id')}
    second=execute(dataset,model('ok'),episode_ids=['case-B'],runs_root=tmp_path/'runs',remote_tools=client)
    manifest=json.loads((second/'manifest.json').read_text())
    assert manifest['termination']=='completed' and manifest['tool_status']=='ok'
    second_events=saved(second,'diagnostics.jsonl')
    assert not any(e.get('session_id') in first_sids for e in second_events)
    assert not any(e.get('episode_id')=='case-A' for e in second_events)


def test_execute_cancel_closes_session_and_marks_missing_turn_not_run(environment,tmp_path):
    dataset,_,service,client=environment
    run=execute(dataset,FakeModel(KeyboardInterrupt()),episode_ids=['case-A'],runs_root=tmp_path/'runs',remote_tools=client)
    assert json.loads((run/'manifest.json').read_text())['termination']=='interrupted'
    rows=saved(run,'decisions.jsonl')
    assert rows[1]['termination']=='not_executed' and rows[1]['tool_status']=='not_run'
    assert not service.sessions and not list(service.work_directory.iterdir())


def test_chat_remote_error_does_not_hide_environment_failure(environment,tmp_path):
    dataset,_,_,client=environment
    model=FakeModel(calls(call('read','{"mode":"error"}','chat-id')),'responded')
    run=execute(dataset,model,mode='chat',episode_ids=['case-A'],input_fn=lambda _: '/quit',
                runs_root=tmp_path/'runs',remote_tools=client)
    manifest=json.loads((run/'manifest.json').read_text())
    assert manifest['mode']=='chat' and manifest['termination']=='completed_with_errors'
    assert manifest['tool_status']=='error'


def test_lost_create_reply_and_failed_delete_remain_audited(environment,tmp_path,monkeypatch):
    dataset,_,service,client=environment;original=client.request
    def lose(method,path,payload=None):
        if method=='DELETE':raise RemoteError('transport_disconnected')
        value=original(method,path,payload)
        if method=='POST' and path=='/v1/sessions':raise RemoteError('transport_disconnected')
        return value
    monkeypatch.setattr(client,'request',lose)
    with pytest.raises(RemoteError,match='transport_disconnected'):
        execute(dataset,FakeModel(),episode_ids=['case-A'],runs_root=tmp_path/'runs',remote_tools=client)
    run=next((tmp_path/'runs').iterdir());manifest=json.loads((run/'manifest.json').read_text())
    assert manifest['termination']=='error' and manifest['tool_status']=='error'
    events=saved(run,'diagnostics.jsonl')
    assert any(e['kind']=='remote_cleanup' and e['status']=='error' for e in events)
    assert len(service.sessions)==1  # cleanup uncertainty is real; TTL is the fallback, not a success claim
    service.clock=lambda:time.monotonic()+service.ttl_seconds+1
    assert service.reap()==1


def test_execute_image_cache_survives_finally_for_scoring_history(environment,tmp_path):
    dataset,_,service,client=environment
    model=FakeModel(calls(call('read','{"mode":"image"}','image-call')),
                    decision('t1',{'caption':'synthetic'},['hpi','image-output']),
                    decision('t2',{'caption':'synthetic'},['later']))
    run=execute(dataset,model,episode_ids=['case-A'],runs_root=tmp_path/'runs',remote_tools=client)
    history=json.loads((run/'messages.json').read_text())['case-A']
    paths=[Path(part['path']) for m in history if isinstance(m.get('content'),list)
           for part in m['content'] if part['type']=='image' and 'remote-images' in part['path']]
    assert paths and all(path.exists() for path in paths)
    assert 'base64' not in (run/'messages.json').read_text() and not service.sessions
    assert _eval_run(run)==0


def test_agent_atomic_tool_failure_and_keyboard_interrupt_pairing(tmp_path):
    class BadTool(Tool):
        def invoke_call(self,arguments,call_id):
            return ToolResult('bad',[tmp_path/'exists.png',tmp_path/'missing.png'],['must-not-release'])
    (tmp_path/'exists.png').write_bytes(png('red'))
    agent=Agent(FakeModel(calls(call('bad','{}','actual-id')),'handled'),tools=[BadTool('bad','bad',{},lambda:None)])
    assert agent.chat('go')=='handled'
    assert agent.tool_events[0]['status']=='error' and agent.tool_events[0]['error']
    assert not agent.evidence_ids and not agent.evidence_releases
    assert not any(isinstance(m.get('content'),list) for m in agent.history)
    def interrupt():raise KeyboardInterrupt()
    interrupted=Agent(FakeModel(calls(call('cancel','{}','cancel-id'))),tools=[Tool('cancel','cancel',{},interrupt)])
    with pytest.raises(KeyboardInterrupt):interrupted.chat('go')
    assert interrupted.history[-1]['role']=='tool' and interrupted.history[-1]['tool_call_id']=='cancel-id'
    assert interrupted.tool_events[0]['status']=='error'


@pytest.mark.parametrize('value', [{'error':'explicit'},ToolResult('{"error":"explicit"}'),
    ToolResult('contradictory',status='ok',error='failed'),ToolResult('bad',evidence_ids=['leak'],status='error',error='failed')])
def test_local_explicit_errors_are_not_silently_ok(value):
    agent=Agent(FakeModel(calls(call('bad','{}','bad-id')),'handled'),tools=[Tool('bad','bad',{},lambda:value)])
    agent.chat('go')
    assert agent.tool_events[0]['status']=='error' and not agent.evidence_ids


@pytest.mark.parametrize('malformation', ['duplicate_ids','image_id_missing','error_with_evidence'])
def test_response_evidence_is_strict(environment,tmp_path,monkeypatch,malformation):
    dataset,_,_,client=environment;original=client.request
    def wrong(method,path,payload=None):
        value=original(method,path,payload)
        if path.endswith('/calls'):
            if malformation=='duplicate_ids':value['evidence_ids']=['same','same']
            elif malformation=='error_with_evidence':value.update(status='error',error='failed')
            else:value['evidence_ids']=[]
        return value
    with client.session('case-A',tmp_path/'cache') as session:
        session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        monkeypatch.setattr(client,'request',wrong)
        with pytest.raises(RemoteError,match='response_invalid'):
            session.call('bad-response','read',{'mode':'image'})
        assert not list(session.cache_directory.iterdir())


def test_http_loopback_real_transport_and_negative_probe(environment,tmp_path):
    dataset,_,service,direct=environment
    server=ToolsHTTPServer(('127.0.0.1',0),service)
    thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.01},daemon=True);thread.start()
    config=direct.config.model_copy(update={'base_url':f'http://127.0.0.1:{server.server_port}'})
    client=RemoteClient(config)
    try:
        assert client.info().protocol==PROTOCOL
        with pytest.raises(RemoteError,match='endpoint_unknown'):client.request('GET','/v1/not-a-tool')
        with client.session('case-A',tmp_path/'cache') as session:
            session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
            assert session.call('http-real-id','read',{}).status=='ok'
            failed=session.call('http-failed-id','read',{'mode':'error'})
            assert failed.status=='error' and failed.error=='backend_failed'
        assert not service.sessions
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


@pytest.mark.parametrize('failure', [TimeoutError(),ConnectionResetError()])
def test_http_transport_timeouts_and_disconnects_are_never_retried(environment,monkeypatch,failure):
    _,_,_,direct=environment;counts={'connect':0,'request':0,'close':0}
    class Connection:
        sock=None
        def __init__(self,*a,**kw):self.timeout=kw['timeout'];self.sock=self
        def connect(self):counts['connect']+=1
        def settimeout(self,value):assert value==direct.config.request_timeout_seconds
        def request(self,*args):counts['request']+=1;raise failure
        def close(self):counts['close']+=1
    monkeypatch.setattr('http.client.HTTPConnection',Connection)
    client=RemoteClient(direct.config)
    with pytest.raises(RemoteError,match='transport_'):
        client.request('POST','/v1/sessions',{})
    assert counts=={'connect':1,'request':1,'close':1}


def test_http_loopback_timeout_has_unknown_outcome_and_never_replays(environment,tmp_path):
    dataset,_,service,direct=environment
    server=ToolsHTTPServer(('127.0.0.1',0),service)
    thread=threading.Thread(target=server.serve_forever,kwargs={'poll_interval':0.01},daemon=True);thread.start()
    config=direct.config.model_copy(update={'base_url':f'http://127.0.0.1:{server.server_port}', 'request_timeout_seconds':0.02})
    client=RemoteClient(config)
    try:
        with client.session('case-A',tmp_path/'cache') as session:
            session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
            backend=service.sessions[session.session_id].backend
            with pytest.raises(RemoteError,match='transport_timeout'):
                session.call('no-replay','read',{'mode':'slow'})
            assert backend.count==1 and session.poisoned
        assert session.cleanup_error=='transport_timeout'
        assert any(e.get('error')=='transport_timeout' for e in client.events)
    finally:
        server.shutdown();server.server_close();thread.join(timeout=2)


@pytest.mark.parametrize('change', ['bad_base64','wrong_mime','wrong_digest'])
def test_image_content_is_verified_before_backend_visibility(environment,tmp_path,change):
    dataset,_,service,client=environment
    with client.session('case-A',tmp_path/'cache') as session:
        image={'evidence_id':'image-1','media_type':'image/png','sha256':digest(dataset/'artifacts/first.png'),
               'data_base64':base64.b64encode((dataset/'artifacts/first.png').read_bytes()).decode()}
        if change=='bad_base64':image['data_base64']='!not base64'
        elif change=='wrong_mime':image['media_type']='image/jpeg'
        else:image['sha256']='0'*64
        with pytest.raises(RemoteError):
            session._post('evidence',{'turn_id':'t1','evidence_ids':['hpi','image-1'],'images':[image]})
        assert service.sessions[session.session_id].backend.images=={}


def test_client_refuses_oversized_visible_image_before_network(environment,tmp_path):
    dataset,_,_,client=environment
    from ama.remote_tools.protocol import MAX_IMAGE
    with client.session('case-A',tmp_path/'cache') as session:
        path=dataset/'artifacts/first.png';path.write_bytes(b'x'*(MAX_IMAGE+1))
        before=len(client.requests)
        with pytest.raises(RemoteError,match='image_limit'):
            session.release(load_dataset(dataset).episodes[0].turns[0],dataset)
        assert len(client.requests)==before
        assert any(e['kind']=='remote_evidence' and e['status']=='error' for e in client.events)


@pytest.mark.parametrize('method', ['close','reap'])
def test_cleanup_failure_does_not_prevent_other_sessions_cleanup(environment,tmp_path,method):
    _,_,service,client=environment
    with client.session('case-A',tmp_path/'a') as a, client.session('case-B',tmp_path/'b') as b:
        first=service.sessions[a.session_id].backend;second=service.sessions[b.session_id].backend
        def fail():raise RuntimeError('PRIVATE backend cleanup failure')
        first.close=fail
        if method=='close':
            result=service.close()
            assert result=={'status':'error','cleanup_failures':1}
        else:
            service.clock=lambda:time.monotonic()+service.ttl_seconds+1
            assert service.reap()==2
            with pytest.raises(RemoteError,match='session_cleanup_failed'):client.info()
        assert second.closed and not service.sessions
        assert service.cleanup_failures==1 and not list(service.work_directory.iterdir())


@pytest.mark.parametrize('interrupt', [KeyboardInterrupt('cancel cleanup'),SystemExit(130)])
def test_cleanup_interruption_records_error_and_propagates_original(environment,tmp_path,monkeypatch,interrupt):
    _,_,_,client=environment;original=client.request
    def interrupt_delete(method,path,payload=None):
        if method=='DELETE':raise interrupt
        return original(method,path,payload)
    with pytest.raises(type(interrupt)) as raised:
        with client.session('case-A',tmp_path/'cache'):
            monkeypatch.setattr(client,'request',interrupt_delete)
    assert raised.value is interrupt
    event=client.events[-1]
    assert event['kind']=='remote_cleanup' and event['status']=='error' and event['error']=='cleanup_interrupted'


@pytest.mark.parametrize('mode', ['run','chat'])
@pytest.mark.parametrize('tool_request', [call('read','not json','bad-args'),call('unknown','{}','unknown-tool')])
def test_agent_local_remote_failure_is_reflected_in_manifest_without_any_remote_call(environment,tmp_path,mode,tool_request):
    dataset,_,_,client=environment
    model=FakeModel(calls(tool_request),decision('t1',{'caption':'synthetic'},['hpi']),
                    decision('t2',{'caption':'synthetic'},['later']))
    run=execute(dataset,model,mode=mode,episode_ids=['case-A'],input_fn=lambda _: '/quit',
                runs_root=tmp_path/'runs',remote_tools=client)
    manifest=json.loads((run/'manifest.json').read_text())
    assert manifest['tool_status']=='error' and manifest['termination']=='completed_with_errors'
    assert not any(e['kind']=='remote_call' for e in client.events)
    if mode=='run':
        first=saved(run,'decisions.jsonl')[0]
        assert first['termination']=='completed' and first['decision'] is not None
