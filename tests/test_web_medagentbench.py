"""Protocol tests against a synthetic HTTP server, never medical accuracy tests."""
import json
import os
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
import urllib.request
from urllib.parse import urlsplit, parse_qs

import pytest

from ama.web_medagentbench import FHIR, MedAgentBenchLab


@pytest.fixture
def service():
    calls = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args): pass
        def do_GET(self):
            calls.append(self.path)
            if 'redirect' in self.path:
                self.send_response(302); self.send_header('Location','http://example.com/'); self.end_headers(); return
            if 'retry' in self.path and sum('retry' in x for x in calls) == 1:
                self.send_response(503); self.end_headers(); return
            if '/metadata' in self.path:
                data = {'resourceType':'CapabilityStatement','software':{'name':'fixture'}}
            elif '_summary=count' in self.path:
                data = {'resourceType':'Bundle','total':100}
            else:
                key = parse_qs(urlsplit(self.path).query).get('identifier',['S6534835'])[0]
                data = {'resourceType':'Bundle','total':1,'entry':[{'resource':{'resourceType':'Patient','id':key,'birthDate':'1932-12-29'}}]}
            body=json.dumps(data).encode();self.send_response(200);self.send_header('Content-Type','application/fhir+json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    yield FHIR(f'http://127.0.0.1:{server.server_port}/fhir/',timeout=1), calls
    server.shutdown()


class FakeModel:
    last_usage={'completion_tokens':10}
    last_finish_reason='stop'
    on_request=None
    responses=[]
    def complete(self, messages, tools=None):
        assert not tools
        if self.on_request:self.on_request({'endpoint':'fixture','payload':{'messages':messages,'model':'fixture'}})
        return {'role':'assistant','content':self.responses.pop(0),'reasoning_content':'Fixture reasoning, not a real model.'}


@pytest.fixture
def lab(tmp_path, service, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    fixture = Path(os.environ.get("AMA_MEDAGENTBENCH_SOURCE", repo / "local_data/medagentbench"))
    if not (fixture / "SOURCE.json").is_file():
        pytest.skip("pinned MedAgentBench fixtures require AMA_MEDAGENTBENCH_SOURCE")
    source = tmp_path / "local_data/medagentbench"
    source.parent.mkdir()
    shutil.copytree(fixture, source)
    monkeypatch.setenv("AMA_MEDAGENTBENCH_SOURCE", str(source))
    app=SimpleNamespace(config_path=tmp_path/'ama.json',runs_root=tmp_path/'runs',replicas=None,
                        models={'fixture':{}},model_factory=lambda *_args:FakeModel(),get_config=lambda:{'models':[]})
    app.runs_root.mkdir()
    lab=MedAgentBenchLab(app);lab.fhir=service[0]
    return lab


def wait(run):
    deadline=time.monotonic()+4
    while run.busy and time.monotonic()<deadline:time.sleep(.01)
    assert not run.busy


def test_real_get_retry_and_media_type(service):
    fhir,calls=service
    r=fhir.action('GET '+fhir.base+'Patient?name=retry')
    assert r['ok'] and not r['simulated'] and r['data']['total']==1
    assert len(r['attempts'])==2
    assert all('_format=json' in p for p in calls)


@pytest.mark.parametrize('url',['http://example.com/fhir/Patient','http://127.0.0.1:8000/fhir/Patient','../secrets','Patient/%2e%2e','file:///etc/passwd','Patient#fragment','Patient/../Observation'])
def test_restrict_tool_targets(service,url):
    with pytest.raises(ValueError):service[0].url(url)


def test_no_redirect_and_no_post_mutation(service):
    fhir,calls=service
    assert not fhir.get('Patient?name=redirect')['ok']
    before=len(calls)
    r=fhir.action('POST '+fhir.base+'Observation\n{}')
    assert r['ok'] and r['simulated'] and not r['schema_validated'] and not r['persisted']
    assert len(calls)==before
    assert not fhir.action('POST '+fhir.base+'Observation\n{bad')['ok']
    final = fhir.action('FINISH(not JSON)')
    assert final['method'] == 'FINISH' and final['raw_answer'] == 'not JSON' and not final['json_list_valid']


def test_pagination_stays_on_local_fhir(service):
    fhir, _ = service
    page = fhir.base.rstrip('/') + '?_getpages=3c2e1f58-db3c-4900-80cf-2307933b50bc&_getpagesoffset=20&_count=20&_format=json&_pretty=true&_bundletype=searchset'
    assert fhir.get(page)['ok']
    with pytest.raises(ValueError):fhir.url(page + '&url=http://example.com')


def test_dataset_prompt_excludes_evaluation_fields(lab):
    assert len(lab.list_cases())==300
    assert len(lab.list_cases(task='task2'))==30
    c=lab.case('task1_1')
    prompt=c['input'][0]['content']
    assert 'S6534835' not in prompt and 'eval_MRN' not in prompt
    assert 'sol' not in c and 'eval_MRN' not in c
    assert 'Peter Stafford' in prompt


def test_step_reasoning_human_input_finish_and_export(lab):
    FakeModel.responses=['GET '+lab.fhir.base+'Patient?name=Peter', 'FINISH(["S6534835"])']
    result=lab.start({'case_id':'task1_1','auto':False})
    run=lab.runs[result['id']]
    run.dispatch(False);wait(run)
    assert run.status=='paused' and run.round==1
    run.dispatch(False,'Please finish now.');wait(run)
    assert run.status=='completed' and run.results[0]['grade']['success']
    assert run.modified
    events=[json.loads(x) for x in (run.path/'trace.jsonl').read_text().splitlines()]
    assert any(e['data']['message'].get('reasoning_content') for e in events if e['type']=='model_response')
    assert any(e['type']=='model_request' for e in events)
    assert any(e['type']=='human_message' for e in events)
    assert (run.path/'initial_request.json').exists()
    assert lab.export(run.id).startswith(b'PK')


def test_stop_during_response_preserves_response_no_tool(lab):
    release=threading.Event();entered=threading.Event()
    class Slow(FakeModel):
        def complete(self,*args,**kwargs):
            entered.set();release.wait(2);return {'content':'GET '+lab.fhir.base+'Patient?name=test'}
    lab.app.model_factory=lambda *_:Slow()
    row=lab.start({'case_id':'task1_1'})
    run=lab.runs[row['id']];assert entered.wait(2)
    lab.control(run.id,{'action':'stop'});release.set();wait(run)
    assert run.status=='cancelled'
    assert any(e['type']=='model_response' for e in run.events)
    assert not any(e['type']=='tool_result' for e in run.events)


def test_batch_histories_isolated_and_limit_counted(lab):
    FakeModel.responses=['FINISH(["S6534835"])','FINISH(["S6426560"])']
    row=lab.start({'case_ids':['task1_1','task1_2']});run=lab.runs[row['id']];wait(run)
    assert len(run.results)==2 and all(r['grade']['success'] for r in run.results)
    assert 'Peter Stafford' not in run.messages[0]['content']
    FakeModel.responses=['GET '+lab.fhir.base+'Patient?name=Peter']
    row=lab.start({'case_id':'task1_1','max_rounds':1});run=lab.runs[row['id']];wait(run)
    assert run.results[0]['status']=='round_limit' and run.results[0]['grade'] is None


def test_official_grader_error_not_wrong_answer(lab):
    lab.fhir.get=lambda *_args:{'ok':False,'error':'offline'}
    result=lab.grade(lab.cases['task2_1'],[], '[90]')
    assert result['status']=='grading_error' and result['success'] is None


def test_recovery_and_duplicate_runs(lab):
    row=lab.start({'auto':False});key=row['id']
    with pytest.raises(ValueError):lab.start({'auto':False})
    lab.runs.clear();lab.recover_interrupted()
    assert lab.get(key)['status']=='interrupted'
    assert lab.detail(key,1)['type']=='case_started'


def test_web_routes_and_real_fixture_roundtrip(lab, tmp_path):
    from ama.web import WebApp, create_server
    from tests.test_web import Client
    config=tmp_path/'ama.json'
    config.write_text(json.dumps({'models':{'qwen35':{'model':'fixture','base_url':'http://127.0.0.1:9/v1','api_key_env':'UNUSED'}}}))
    app=WebApp(config,tmp_path/'web-runs',model_factory=lambda *_:FakeModel())
    app.medagentbench.fhir=lab.fhir
    server=create_server(app,port=0)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    client=Client(app,server)
    try:
        assert client.request('/medagentbench')[0]==200
        assert client.request('/api/medagentbench/config')[1]['count']==300
        assert client.request('/api/medagentbench/health')[1]['ready']
        status,result,_=client.request('/api/medagentbench/tool-test',{'action':'GET '+lab.fhir.base+'Patient?name=Peter'})
        assert status==200 and result['result']['data']['total']==1
        assert client.request('/api/medagentbench/tool-test',{'action':'GET http://example.com/Patient'})[0]==400
        FakeModel.responses=['GET '+lab.fhir.base+'Patient?name=Peter','FINISH(["S6534835"])']
        status,run,_=client.request('/api/medagentbench/runs',{'case_id':'task1_1'})
        assert status==202
        wait(app.medagentbench.runs[run['id']])
        status,run,_=client.request('/api/medagentbench/runs/'+run['id'])
        assert run['results'][0]['grade']['success']
        assert client.request('/api/medagentbench/runs/'+run['id']+'/events/1')[1]['type']=='case_started'
        assert client.request('/api/medagentbench/runs/'+run['id']+'/export')[1].startswith(b'PK')
        assert client.request('/api/sessions')[1]['active']==[]
    finally:
        server.shutdown();server.server_close()
