import json
from pathlib import Path
from types import SimpleNamespace
import urllib.error

from scripts import medthink_expert_pass1 as batch


def test_transport_retry_reuses_id_and_never_redraws_completed_answer(tmp_path, monkeypatch):
    monkeypatch.setenv('AISTUDIO_API_KEY', 'local')
    monkeypatch.setattr(batch.time, 'sleep', lambda *_: None)
    requests = []
    class Response:
        def __enter__(self):
            from io import BytesIO
            return BytesIO(json.dumps({'choices': [{'message': {'role': 'assistant', 'content': 'Final diagnosis: X'},
                                                   'finish_reason': 'stop'}]}).encode())
        def __exit__(self, *_): pass
    class Opener:
        def open(self, request, timeout):
            requests.append(request)
            if len(requests) == 1:
                raise urllib.error.URLError('Transient transport failure')
            return Response()
    monkeypatch.setattr(batch.urllib.request, 'build_opener', lambda *_: Opener())
    model = batch.RecordedModel('qwen35', {'base_url': 'http://localhost:1/v1', 'model': 'Qwen3.5-9B',
                                'api_key_env': 'AISTUDIO_API_KEY', 'temperature': 1.}, 600, tmp_path)
    reply = model.complete([{'role': 'user', 'content': 'Question'}])
    assert reply['content'] == 'Final diagnosis: X'
    assert len(requests) == 2
    assert requests[0].headers['Idempotency-key'] == requests[1].headers['Idempotency-key']
    assert requests[0].data == requests[1].data
    assert (tmp_path / 'main-request-01/response.json').exists()


def test_single_trajectory_resume_and_judge_data_separation(tmp_path, monkeypatch):
    from ama.web import WebApp
    from ama.web_medthink import MEDTHINK_SYSTEM
    from ama.domain_expert_tools import EXPERT_TOOL_NAMES
    monkeypatch.setenv('AISTUDIO_API_KEY', 'local')
    batch.write_json(tmp_path / 'ama.json', {'models': {'qwen35': {
        'base_url': 'http://localhost:1/v1', 'model': 'Qwen3.5-9B', 'api_key_env': 'AISTUDIO_API_KEY'}}})
    histories=[]
    class FakeModel:
        name='qwen35'
        last_usage=None
        last_finish_reason='stop'
        config={}
        timeout=600
        on_request=None
        def complete(self, history, tools=None, *, tool_choice=None):
            histories.append(json.loads(json.dumps(history)))
            return {'role':'assistant','content':'Final diagnosis: ReferenceDiagnosis'}
    monkeypatch.setattr(batch, 'WebApp', lambda config, records, model_factory: WebApp(
        config, records, model_factory=lambda *_: FakeModel()))
    case={'case_id':'medthink-test-000001','case':{'id':'medthink-test-000001','number':1,
          'clinical_history':'Clinical input','imaging_findings':'HIDDEN findings',
          'question':'Question','is_longitudinal':False,'images':[]},
          'reference':{'correct_answer_text':'ReferenceDiagnosis','title':'HIDDEN title','discussion':'HIDDEN discussion'}}
    class Dataset:
        path=Path('fixture.parquet')
        def case(self, _):return case['case']
        def reference(self, _):return case['reference']
        def fingerprint(self):return 'fixture-sha'
    manifest={'endpoint':'http://localhost:1','input_config':{'agent_image_indices':[],'include_findings':False},
              'agent_config':{'model':'qwen35','system':MEDTHINK_SYSTEM,'thinking':True,'temperature':1.,
                              'max_calls':32,'tools':list(EXPERT_TOOL_NAMES)}}
    judge_calls=[]
    def fake_judge(folder, result, source, manifest, judge):
        judge_calls.append(result['prediction'])
        return {'status':'judged','score':1,'label':'equivalent'}
    monkeypatch.setattr(batch,'judge_answer',fake_judge)
    a=batch.run_case(tmp_path,case,Dataset(),manifest,None)
    b=batch.run_case(tmp_path,case,Dataset(),manifest,None)
    assert a==b and a['repeat']==1 and a['f1']==1 and a['judge']['score']==1
    assert len(histories)==len(judge_calls)==1
    model_input=json.dumps(histories[0])
    for private in ['ReferenceDiagnosis','HIDDEN findings','HIDDEN title','HIDDEN discussion']:
        assert private not in model_input
    assert 'Treat each tool' in model_input


def test_pending_and_judge_failures_do_not_shrink_fixed_denominator(tmp_path):
    result={'case_number':1,'judge':{'score':0,'status':'judge_failed','label':None},'f1':0.2,
            'failure':None}
    summary=batch.summarize(tmp_path,{'case_count':500},[result],{},'running')
    assert summary['pass_at_1'] is None
    assert summary['judge_status']=={'judge_failed':1}
    assert summary['expected']==500
