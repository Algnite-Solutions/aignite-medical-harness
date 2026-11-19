"""Search UI tests use a synthetic FHIR server and deterministic fake models."""
import copy
import gzip
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs,urlsplit

import pytest
from tests.test_web_medagentbench import lab,service
from ama.web_medagentbench_search import MedBenchSearchLab


class TaskModel:
    on_request=None
    last_usage={'completion_tokens':5}
    last_finish_reason='stop'
    def complete(self,history,tools=None):
        assert tools is None
        if self.on_request:self.on_request({'endpoint':'http://fixture/chat/completions','payload':{'messages':copy.deepcopy(history),'model':'fixture'}})
        if 'private assessment only' in history[-1]['content']:
            data={'final_answer':[3.8],'decision':'no_order','remaining_actions':[]}
            if '"evidence_sufficiency"' in history[-1]['content']:data['evidence_sufficiency']=8
            content=json.dumps(data)
        else:content='FINISH([3.8])'
        return {'role':'assistant','content':content,'reasoning_content':'Fixture reasoning, not real model output.'}


@pytest.fixture
def search_lab(lab):
    repo=Path(__file__).resolve().parents[1]
    for name in ['search-depth','src']:(lab.app.config_path.parent/name).symlink_to(repo/name,target_is_directory=True)
    lab.app.model_factory=lambda *_:TaskModel()
    original=lab.fhir.get
    def get(url):
        if 'Observation?' in url:
            return {'ok':True,'status_code':200,'url':lab.fhir.url(url),'data':{'resourceType':'Bundle','entry':[
                {'resource':{'effectiveDateTime':'2023-11-12T12:00:00+00:00','valueQuantity':{'value':3.8}}}]}}
        return original(url)
    bench=MedBenchSearchLab(lab.app);bench.fhir=lab.fhir;bench.fhir.get=get
    return bench


def wait(run):
    end=time.monotonic()+5
    while run.busy and time.monotonic()<end:time.sleep(.01)
    assert not run.busy


@pytest.mark.parametrize('metric',['answer_concentration','evidence_sufficiency','oracle_similarity'])
def test_ui_search_all_three_metrics_real_loop_and_raw_records(search_lab,metric):
    row=search_lab.start({'case_id':'task9_1','metric':metric,'depth':2,'candidates':2,'eval_samples':2})
    run=search_lab.runs[row['id']];wait(run)
    assert run.status=='completed' and run.results[0]['grade']['success']
    assert run.round==1
    es=run.events
    chosen=next(e for e in es if e['type']=='checkpoint_selected')
    assert chosen['data']['committed_steps']==1
    requests=[e for e in es if e['type']=='model_request']
    assert requests and any(e['data']['role']=='agent' for e in requests)
    for req in requests:
        detail=search_lab.detail(run.id,req['sequence'])
        assert detail['data']['request']['payload']['messages']
    responses=[e for e in es if e['type']=='model_response']
    assert all(e['data']['message']['reasoning_content'] for e in responses)
    assert (run.path/'initial_actor_request.json').is_file()
    assert (run.path/'initial_probe_request.json').is_file()
    assert search_lab.export(run.id).startswith(b'PK')
    snapshot=run.snapshot()
    assert any('candidate_endpoints' in e for e in snapshot['events'])
    assert all('message' not in e for e in snapshot['events'])


def test_unsupported_case_and_invalid_search_settings_are_rejected(search_lab):
    for payload in [{'case_id':'task1_1'},{'case_id':'task9_1','depth':4},
                    {'case_id':'task9_1','metric':'invented'}, {'case_id':'task9_1','candidates':100},
                    {'case_id':'task9_1','eval_samples':True}]:
        with pytest.raises(ValueError):search_lab.start(payload)


def test_read_only_batch_job_tree_and_actual_request(search_lab):
    key='medagentbench_task9_search_20261026_162858';root=search_lab.experiments/key
    root.mkdir(parents=True);(root/'plan.json').write_text('{}');(root/'summary.json').write_text('{"status":"running"}')
    job=root/'jobs/answer_concentration/depth-2/task9_1/repeat-01';job.mkdir(parents=True)
    with gzip.open(job/'request.json.gz','wt') as f:json.dump({'payload':{'messages':[{'role':'user','content':'task'}]}},f)
    events=[{'sequence':1,'kind':'model_request','request_path':'request.json.gz'},
            {'sequence':2,'kind':'metric_evaluation','label':'checkpoint-001/root-000/path-000/evaluate','score':.5,
             'samples':[{'large_private_detail':'not in overview'}]}]
    (job/'trace.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
    assert search_lab.batches()[0]['id']==key
    d=search_lab.job(key,'answer_concentration',2,'task9_1')
    assert len(d['events'])==2 and 'samples' not in d['events'][1]
    assert search_lab.job(key,'answer_concentration',2,'task9_1',1)['request']['payload']['messages']
    assert 'samples' in search_lab.job(key,'answer_concentration',2,'task9_1',2)
    for bad in ['../../secrets','medagentbench_task9_search_../x']:
        with pytest.raises(ValueError):search_lab.batch(bad)
    with pytest.raises(ValueError):search_lab.job(key,'answer_concentration',2,'task9_999')


def test_search_routes_with_a_real_local_http_server(search_lab,tmp_path):
    from ama.web import WebApp,create_server
    from tests.test_web import Client
    config=tmp_path/'ama.json';config.write_text(json.dumps({'models':{'qwen35':{'model':'fixture','base_url':'http://127.0.0.1:9/v1','api_key_env':'UNUSED'}}}))
    app=WebApp(config,tmp_path/'web-runs',model_factory=lambda *_:TaskModel())
    app.medagentbench_search=search_lab
    server=create_server(app,port=0);threading.Thread(target=server.serve_forever,daemon=True).start();client=Client(app,server)
    try:
        assert client.request('/medagentbench/search')[0]==200
        assert client.request('/medagentbench-search.js')[0]==200
        cfg=client.request('/api/medagentbench-search/config')[1]
        assert len(cfg['metrics'])==3 and cfg['supported_tasks']==['task9']
        assert len(client.request('/api/medagentbench-search/cases')[1])==30
        status,row,_=client.request('/api/medagentbench-search/runs',{'case_id':'task9_1','metric':'oracle_similarity','candidates':2,'eval_samples':2})
        assert status==202
        run=search_lab.runs[row['id']];wait(run)
        assert client.request('/api/medagentbench-search/runs/'+run.id)[1]['status']=='completed'
        event=next(e for e in run.events if e['type']=='model_request')
        assert client.request(f'/api/medagentbench-search/runs/{run.id}/events/{event["sequence"]}')[1]['data']['request']['payload']
        assert client.request('/api/medagentbench-search/runs/'+run.id+'/export')[1].startswith(b'PK')
        prefix='/api/medagentbench-search/search/'
        assert client.request(prefix+'cases')[1]['total']==30
        assert client.request(prefix+'config')[1]['defaults']['max_steps']==8
        snap=client.request(prefix+'runs/'+run.id+'?after=0&limit=2')[1]
        assert len(snap['events'])==2 and snap['has_more']
        assert client.request(prefix+'runs/'+run.id+'/input')[1]['history'][0]['role']=='user'
        detail=client.request(prefix+f'runs/{run.id}/events/{event["sequence"]}')[1]
        assert detail['request']['payload']['messages']

        assert client.request('/api/medagentbench-search/runs',{'case_id':'task1_1'})[0]==400
    finally:server.shutdown();server.server_close()


def test_reference_search_contract_paging_full_details_and_depth_zero(search_lab):
    from ama.web_medagentbench_search_view import SearchView
    view=SearchView(search_lab)
    assert view.cases()['total']==30
    assert view.config()['defaults']['max_steps']==8
    assert len(view.config()['metrics'])==3
    row=view.start({'case_id':'task9_1','metric':'oracle_similarity','depth':0,'max_steps':2,'candidates':1,'eval_samples':1,'rollouts':1,'max_inflight':1,'max_api_calls':20})
    run=search_lab.runs[row['id']];wait(run)
    snap=view.snapshot(run.id,0,2)
    assert len(snap['events'])==2 and snap['has_more']
    assert snap['report']['official_success'] is True
    assert snap['report']['config']['max_steps']==2
    assert not snap['report']['read_only']
    assert not any(e['type']=='metric_sample' for e in run.events)
    req=next(e for e in run.events if e['type']=='model_request')
    assert view.detail(run.id,req['sequence'])['request']['payload']['messages']
    assert view.input(run.id)['history'][0]['role']=='user'
    assert view.listing()['active'] is None


def test_normalized_fhir_results_and_plan_scores_preserve_actual_values():
    from ama.web_medagentbench_search_view import event_view
    raw={'kind':'tool_result','sequence':1,'label':'checkpoint-001/root-000/step-001','ok':True,
         'url':'http://127.0.0.1/fhir/Observation','data':{'entry':[{'value':3.2}]*100}}
    compact=event_view(raw)
    assert len(compact['content_preview'])<=600 and compact['action_summary']=='GET Observation'
    full=event_view(raw,True)
    assert len(json.loads(full['content'])['data']['entry'])==100
    raw={'kind':'metric_sample','sequence':2,'plan':{'final_answer':[3.2],'decision':'order','remaining_actions':[],
         'evidence_sufficiency':8,'error':None},'official_grade':{'success':False}}
    compact=event_view(raw)
    assert compact['sample']['evidence_sufficiency']==8
    assert compact['sample']['oracle_similarity']==0
    assert compact['sample']['task_plan']['final_answer']==[3.2]


def test_batch_view_is_read_only_with_exact_step_results(search_lab):
    from ama.web_medagentbench_search_view import SearchView
    view=SearchView(search_lab)
    key='medagentbench_task9_search_20261026_162858';root=search_lab.experiments/key
    root.mkdir(parents=True)
    (root/'plan.json').write_text(json.dumps({'created_at':'2026-10-26T00:00:00Z','candidates':8,'rollouts':1,'eval_samples':8,'max_steps':8,
        'jobs':[{'metric':'oracle_similarity','depth':2,'case_id':'task9_1'}]}))
    (root/'summary.json').write_text(json.dumps({'completed':0,'expected':270,'active':[{'metric':'oracle_similarity','depth':2,'case_id':'task9_1'}]}))
    job=root/'jobs/oracle_similarity/depth-2/task9_1/repeat-01';job.mkdir(parents=True)
    events=[{'kind':'branch_step','sequence':1,'time':'2026-10-26T00:00:00Z','label':'checkpoint-001/root-000/step-001','terminal':False},
            {'kind':'tool_result','sequence':2,'time':'2026-10-26T00:00:01Z','label':'checkpoint-001/root-000/path-000/step-002',
             'method':'POST','url':'http://127.0.0.1/fhir/ServiceRequest','ok':True,'payload':{'priority':'routine'},'simulated':True}]
    trace=job/'trace.jsonl';trace.write_text(''.join(json.dumps(e)+'\n' for e in events));before=trace.read_bytes()
    rid=view.virtual_id(key,'oracle_similarity',2,'task9_1')
    snap=view.snapshot(rid)
    assert snap['report']['read_only'] and snap['report']['status']=='running'
    assert snap['events'][1]['action_summary']=='POST ServiceRequest'
    assert json.loads(view.detail(rid,2)['content'])['payload']['priority']=='routine'
    assert view.listing()['latest_batch']==rid
    with pytest.raises(ValueError):view.stop(rid)
    assert trace.read_bytes()==before
