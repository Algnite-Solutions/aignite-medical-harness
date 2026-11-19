"""Real HTTP/search integration with deterministic model transport; no live GPUs."""
from io import BytesIO
import copy
import gzip
import json
from pathlib import Path
import threading
import time
import zipfile

import pytest

from ama.model import wire_messages
from ama.web_search import LiveTrace, engine
from tests.test_web import SECRET, serve, SII_IMAGE_TOOL  # noqa: F401
from tests.test_web_medthink import dataset  # noqa: F401


@pytest.fixture
def models(monkeypatch):
    requests = []
    lock = threading.Lock()
    gate = threading.Event()
    gate.set()

    class RecordedModel:
        def __init__(self, name, config, timeout):
            self.name, self.config, self.timeout = name, config, timeout
            self.on_request = None
            self.last_usage = {'prompt_tokens': 10, 'completion_tokens': 3, 'total_tokens': 13}
            self.last_finish_reason = 'stop'

        def complete(self, history, tools=None):
            payload = {'model': self.config['model'], 'messages': wire_messages(history),
                       **{k:v for k,v in self.config.items() if k in ['temperature', 'chat_template_kwargs', 'max_tokens']}}
            if tools:
                payload['tools'] = tools
            self.on_request({'endpoint': self.config['base_url']+'/chat/completions', 'payload': payload})
            with lock:
                requests.append(copy.deepcopy(payload))
            assert gate.wait(5), 'test request gate timed out'
            pixels = any(isinstance(m.get('content'), list) for m in history)
            if pixels:
                text = 'A round visible opacity is present.'
            elif tools and history[-1]['role'] != 'tool':
                return {'role': 'assistant', 'content': None, 'reasoning_content': 'Inspect the original by ID.',
                        'tool_calls': [{'id': 'read-1', 'type': 'function', 'function': {
                            'name': SII_IMAGE_TOOL, 'arguments': json.dumps({'query':'Describe findings.', 'image_ids':['image-6']})}}]}
            elif tools or not str(history[-1]['content']).startswith('Based only'):
                text = 'Final diagnosis: Beta'
            else:
                text = json.dumps({'answer': 'Beta', **({'evidence_sufficiency': 8} if '"evidence_sufficiency"' in history[-1]['content'] else {})})
            return {'role':'assistant','content':text,'reasoning_content':'Recorded test reasoning.'}

    monkeypatch.setattr(engine(), 'Model', RecordedModel)
    return requests, gate


def start(client, **options):
    status, run, _ = client.request('/api/search/runs', {'case_id':'medthink-test-000001',
        'metric':'answer_concentration', 'depth':2, 'candidates':2, 'eval_samples':2, 'max_steps':2, 'max_inflight':4,
        'tools':[SII_IMAGE_TOOL], **options})
    assert status == 202, run
    return run


def settled(client, run):
    for _ in range(500):
        status, value, _ = client.request('/api/search/runs/'+run['id']+'?limit=200')
        assert status == 200, value
        if value['report']['status'] not in {'preparing','running','cancelling','finishing'}:
            return value
        time.sleep(.01)
    pytest.fail('Search did not finish')


def test_routes_config_and_navigation(serve, dataset):
    client = serve()
    for path in ['/search','/search/','/search.js','/search.css']:
        assert client.request(path)[0] == 200
    for path in ['/', '/medthink']:
        page = client.request(path)[1]
        assert b'href="/medthink"' in page
        assert b'href="/search"' not in page and b'href="/medagentbench"' not in page
        assert b'href="/tools"' not in page
    cfg = client.request('/api/search/config')[1]
    assert len(cfg['metrics']) == 4 and cfg['depth_range'] == [0,32]
    assert cfg['defaults']['eval_samples'] == 8 and cfg['defaults']['candidates'] == 8
    assert cfg['defaults']['metric'] == 'semantic_concentration'
    assert cfg['defaults']['tools'] == [SII_IMAGE_TOOL]
    assert [tool['name'] for tool in cfg['tools']] == [SII_IMAGE_TOOL]


def test_live_search_selects_blocks_records_reasoning_and_keeps_gold_out_of_inputs(serve,dataset,models):
    client = serve(); run = start(client); value = settled(client,run)
    report = value['report']; assert report['status'] == 'completed' and report['prediction'] == 'Beta' and report['f1'] == 1
    events = value['events']; kinds = [e['kind'] for e in events]
    assert 'metric_sample' in kinds and 'checkpoint_started' in kinds and 'checkpoint_selected' in kinds
    checkpoint = next(e for e in events if e['kind']=='checkpoint_selected')
    assert checkpoint['committed_actions']==2 and checkpoint['committed_steps']==2
    assert len(checkpoint['candidate_endpoints'])==2
    assert checkpoint['selected_score']==1
    initial = client.request(f"/api/search/runs/{run['id']}/input")[1]
    assert len(initial['images'])==6 and initial['image_delivery']=='tool_only'
    joined=json.dumps(initial)
    assert all(secret not in joined for secret in ['GOLD_DISCUSSION_SECRET','GOLD_CAPTION_SECRET','ANSWER_LEAK_TITLE','FINDINGS_SECRET','Beta'])
    pixels=0
    for req in models[0]:
        text=json.dumps(req)
        assert all(secret not in text for secret in ['GOLD_DISCUSSION_SECRET','GOLD_CAPTION_SECRET','ANSWER_LEAK_TITLE','FINDINGS_SECRET',SECRET])
        image=any(isinstance(m.get('content'),list) for m in req['messages'])
        if image:pixels+=1
        else:assert 'image_url' not in text
    assert pixels == 0
    expert_results = [e for e in events if e["kind"] == "tool_result"]
    assert expert_results
    response=next(e for e in events if e['kind']=='model_response')
    assert 'reasoning_content' not in json.dumps(response)
    exact=client.request(f"/api/search/runs/{run['id']}/events/{response['sequence']}")[1]
    assert exact['message']['reasoning_content']=='Recorded test reasoning.'
    request=next(e for e in events if e['kind']=='model_request')
    exact=client.request(f"/api/search/runs/{run['id']}/events/{request['sequence']}")[1]
    assert exact['request']['payload']['messages'] and SECRET not in json.dumps(exact)


def test_cursor_pagination_history_and_zip_preserve_original_files(serve,dataset,models):
    client=serve();run=start(client,metric='evidence_sufficiency');settled(client,run)
    cursor=0;sequence=[]
    while True:
        value=client.request(f"/api/search/runs/{run['id']}?after={cursor}&limit=3")[1]
        sequence.extend(e['sequence'] for e in value['events']);cursor=value['last_sequence']
        if not value['has_more']:break
    assert sequence==list(range(1,len(sequence)+1))
    status,raw,headers=client.request(f"/api/search/runs/{run['id']}/export")
    assert status==200 and headers['Content-Type']=='application/zip'
    with zipfile.ZipFile(BytesIO(raw)) as archive:
        assert {'report.json','result.json','trace.jsonl','initial_input.json'}<=set(archive.namelist())
        assert len([name for name in archive.namelist() if name.startswith('images/')])==6
        assert json.loads(archive.read('result.json'))['prediction']=='Beta'
        assert any('request.json.gz' in name for name in archive.namelist())
        assert SECRET.encode() not in archive.read('trace.jsonl')
    restarted=serve(runs_root=client.app.runs_root)
    value=restarted.request(f"/api/search/runs/{run['id']}")[1]
    assert value['report']['status']=='completed' and value['events'][0]['sequence']==1


def test_probe_json_with_explanation_and_matching_final_field_is_scored_and_traced(serve,dataset,models,monkeypatch):
    original = engine().Model

    class WrappedProbeModel(original):
        def complete(self, history, tools=None):
            message = super().complete(history, tools)
            if not tools and str(history[-1]['content']).startswith('Based only'):
                message['content'] = ('The obtained findings support this answer.\n```json\n' +
                                      message['content'] + '\n```\n**Final diagnosis:** Beta')
            return message

    monkeypatch.setattr(engine(), 'Model', WrappedProbeModel)
    client = serve()
    value = settled(client, start(client))
    assert value['report']['status'] == 'completed' and value['report']['prediction'] == 'Beta'
    assert value['report']['answer_parser_version'] == client.request('/api/search/config')[1]['answer_parser_version']
    samples = [e['sample'] for e in value['events'] if e['kind'] == 'metric_sample']
    assert samples and all(s['answer'] == 'Beta' and not s['error'] for s in samples)
    assert all(s['extraction_method'] == 'fenced_json+final_field' for s in samples)
    scores = [e['evaluation'] for e in value['events'] if e['kind'] == 'metric_evaluation']
    assert all(e['score'] == 1 and e['invalid_samples'] == 0 for e in scores)


def test_cancel_is_cooperative_and_blocks_overlapping_runs(serve,dataset,models):
    client=serve();models[1].clear();run=start(client)
    for _ in range(100):
        if models[0]:break
        time.sleep(.01)
    assert models[0]
    assert client.request('/api/search/runs',{'case_id':run['case_id']})[0]==409
    status,report,_=client.request(f"/api/search/runs/{run['id']}/stop",{})
    assert status==200 and report['status']=='cancelling'
    assert client.request(f"/api/search/runs/{run['id']}/export")[0]==409
    models[1].set();value=settled(client,run)
    assert value['report']['status']=='cancelled' and value['report']['stop']=='request_budget'
    assert value['report']['model_requests']<=4


def test_depth_zero_has_no_scoring_probes_and_can_read_an_unattached_image(serve,dataset,models):
    client=serve();run=start(client,depth=0,metric='oracle_similarity');value=settled(client,run)
    assert value['report']['status']=='completed'
    assert not any(e['kind'] in ['metric_sample','metric_evaluation','oracle_embedding_request'] for e in value['events'])
    assert any(e['kind']=='tool_call' and e['name']==SII_IMAGE_TOOL for e in value['events'])


@pytest.mark.parametrize('override',[{'depth':-1},{'depth':True},{'depth':33},{'eval_samples':1},
    {'metric':'semantic_concentration','eval_samples':1}, {'semantic_similarity_floor':1},
    {'semantic_similarity_floor':True}, {'semantic_similarity_floor':-.1},
    {'max_inflight':0},{'metric':'bad'},{'metric':[]},{'model':[]},{'tools':['guideline_search']},
    {'tools':['paper_fulltext']},{'tools':['clinical_trial_search']},
    {'tools':[SII_IMAGE_TOOL,SII_IMAGE_TOOL]},{'question':''}])
def test_invalid_settings_do_not_launch_models(serve,dataset,models,override):
    client=serve();assert client.request('/api/search/runs',{'case_id':'medthink-test-000001',**override})[0]==400
    assert not models[0]


def test_oracle_reference_is_only_given_to_evaluator(serve,dataset,models,monkeypatch):
    observed=[]
    class Embeddings:
        def vectors(self,texts,trace,label):
            observed.extend(texts)
            return [[1.,0.] for _ in texts]
    monkeypatch.setattr(engine(),'EmbeddingCache',Embeddings)
    client=serve();run=start(client,metric='oracle_similarity');value=settled(client,run)
    assert value['report']['status']=='completed' and 'Beta' in observed
    assert all('GOLD_DISCUSSION_SECRET' not in json.dumps(p) for p in models[0])
    # References are absent from the initial state and only reach the scorer.
    initial=client.request(f"/api/search/runs/{run['id']}/input")[1]
    assert 'Beta' not in json.dumps(initial)


def test_semantic_metric_scores_answers_without_the_reference(serve,dataset,models,monkeypatch):
    observed=[]
    class Embeddings:
        model='all-MiniLM-L6-v2'
        def __init__(self, **kwargs):
            assert kwargs['event_prefix']=='semantic'
        def vectors(self,texts,trace,label):
            observed.extend(texts)
            return [[1.,0.] for _ in texts]
    monkeypatch.setattr(engine(),'EmbeddingCache',Embeddings)
    client=serve()
    monkeypatch.setattr(client.app.medthink.dataset,'reference',lambda case_id: {'correct_answer_text':'SEMANTIC_GOLD_SECRET'})
    run=start(client,metric='semantic_concentration',semantic_similarity_floor=.75)
    value=settled(client,run)
    assert value['report']['status']=='completed' and 'beta' in observed
    assert 'SEMANTIC_GOLD_SECRET' not in observed
    assert all('SEMANTIC_GOLD_SECRET' not in json.dumps(req) for req in models[0])
    evaluations=[e for e in value['events'] if e['kind']=='metric_evaluation']
    assert evaluations and all(e['evaluation']['score']==1 for e in evaluations)
    assert all('semantic_pairwise' not in e['evaluation'] for e in evaluations)
    raw=client.request(f"/api/search/runs/{run['id']}/events/{evaluations[0]['sequence']}")[1]
    assert raw['semantic_pairwise']['answers']==['beta']
    assert raw['samples'][0]['semantic_support']==1
    assert raw['semantic_score_mode']=='state_concentration' and raw['terminal_answer'] is None
    outcome=json.loads((client.app.search.root/run['id']/'result.json').read_text())
    final=outcome['checkpoints'][-1]
    evaluation=next(row['evaluation'] for row in final['candidate_endpoints'] if row['label']==final['selected'])
    assert evaluation['semantic_score_mode']=='terminal_answer_support'
    assert evaluation['terminal_answer']=='Beta' and evaluation['probe_context']=='before_terminal_answer'


def test_semantic_preflight_failure_never_spends_llm_requests(serve,dataset,models,monkeypatch):
    class BrokenEmbeddings:
        def __init__(self, **kwargs):pass
        def vectors(self,*args):raise ConnectionError('embedding unavailable')
    monkeypatch.setattr(engine(),'EmbeddingCache',BrokenEmbeddings)
    client=serve();run=start(client,metric='semantic_concentration');value=settled(client,run)
    assert value['report']['status']=='failed' and not models[0]
    assert 'embedding unavailable' in value['report']['error']


def test_raw_trace_index_handles_unicode_and_large_reasoning_without_polling_it(tmp_path):
    trace=LiveTrace(tmp_path)
    trace.emit('model_response',label='initial/sample-000',message={'content':'{"answer":"A"}','reasoning_content':'中文'*10000})
    trace.emit('branch_error',label='checkpoint-001/root-000',error='test')
    rows,total=LiveTrace.read(tmp_path,0,1)
    assert total==2 and len(json.dumps(rows))<1000
    assert LiveTrace.detail(tmp_path,1)['message']['reasoning_content']=='中文'*10000
    assert LiveTrace.read(tmp_path,1,10)[0][0]['sequence']==2


def test_gpu_handoff_failure_stops_before_any_model_request(serve,dataset,models,monkeypatch):
    calls=[]
    def handoff(repo,action):
        calls.append(action)
        return {'status':'connection_failed','error':'SSH unavailable'}
    monkeypatch.setattr('ama.web_gpu.handoff',handoff)
    client=serve();client.app.models['qwen35']['base_url']='http://127.0.0.1:8000/v1'
    run=start(client);value=settled(client,run)
    assert value['report']['status']=='failed' and not models[0]
    assert calls==['release'] and client.app.search.active is None


@pytest.mark.parametrize('other_task',[False,True])
@pytest.mark.parametrize('other_batch',[False,True])
def test_gpu_restore_never_preempts_another_actual_ui_task(serve,dataset,models,monkeypatch,other_task,other_batch):
    from types import SimpleNamespace
    calls=[]
    def handoff(repo,action):
        calls.append(action)
        return {'status':'occupancy_stopped' if action=='release' else 'occupancy_started'}
    monkeypatch.setattr('ama.web_gpu.handoff',handoff)
    # Isolate the process inventory from experiments running on the developer's
    # machine, while explicitly testing the real-batch protection path.
    import subprocess
    original=subprocess.check_output
    def process_snapshot(args,**kwargs):
        if args==['ps','-axo','command=']:
            return '/fixture/runner.py --execute' if other_batch else ''
        return original(args,**kwargs)
    monkeypatch.setattr(subprocess,'check_output',process_snapshot)
    client=serve();client.app.models['qwen35']['base_url']='http://127.0.0.1:8000/v1'
    if other_task:client.app.sessions['other-live-task']=SimpleNamespace(status='running')
    run=start(client);value=settled(client,run)
    assert value['report']['status']=='completed'
    assert calls==(['release'] if other_task or other_batch else ['release','restore'])
    saved=json.loads((Path(value['report']['run_dir'])/'gpu_restoration.json').read_text())
    assert saved['status']==('skipped_actual_task' if other_task or other_batch else 'occupancy_started')
