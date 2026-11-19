import base64
from io import BytesIO
import json
from pathlib import Path
from PIL import Image

from scripts import medthink_expert_controls as controls
from ama.tools import ToolResult
from ama.confidence_guidance import TOOL_CONFIDENCE_GUIDANCE


def test_scores_are_hidden_from_agent_but_raw_output_and_uncertainty_are_retained():
    payload={'answer':'Possible lesion.','analysis':'The appearance is uncertain.',
             'confidence':0.937123456,'confidence_details':{'raw_confidence':0.99,'modality':'mri',
                'detected_modality':'ct','modality_mismatch':True,'calibration_scope':'Native training only'},
             'image_ids':['image-1'],'images':[{'image_id':'image-1','sha256':'abc'}]}
    original=ToolResult(json.dumps(payload),evidence_ids=['image-1'],
                        metadata={'status':'completed','confidence':payload['confidence']})
    result=controls.strip_tool_confidence(original)
    visible=json.loads(result.text)
    assert visible['answer']==payload['answer'] and visible['analysis']==payload['analysis']
    assert 'confidence' not in visible and 'confidence_details' not in visible
    assert '0.937123456' not in result.text and 'raw_confidence' not in result.text
    assert visible['image_applicability']['modality_mismatch'] is True
    assert result.evidence_ids==['image-1']
    assert result.metadata['confidence']==0.937123456
    assert json.loads(result.metadata['confidence_ablation']['original_tool_text'])==payload
    assert 'confidence' in original.text


def test_session_has_no_scoring_guidance_and_tools_do_not_promise_scores(tmp_path,monkeypatch):
    monkeypatch.setenv('AISTUDIO_API_KEY','local')
    config=tmp_path/'ama.json'
    controls.base.write_json(config,{'models':{'qwen35':{'base_url':'http://localhost:1/v1',
        'model':'Qwen3.5-9B','api_key_env':'AISTUDIO_API_KEY'}},
        'image_analysis_service':{'base_url':'http://localhost:1'}})
    class FakeModel:
        name='qwen35';config={};timeout=600;on_request=None
    app=controls.NoConfidenceApp(config,tmp_path/'records',model_factory=lambda *_:FakeModel())
    info=app.create_session({'model':'qwen35','system':controls.base.MEDTHINK_SYSTEM,'tools':list(controls.base.EXPERT_TOOL_NAMES)})
    session=app.sessions[info['id']]
    assert TOOL_CONFIDENCE_GUIDANCE not in session.agent.history[0]['content']
    assert TOOL_CONFIDENCE_GUIDANCE not in session.config['system']
    assert len(session.agent.tools)==8
    for tool in session.agent.tools.values():
        assert 'confidence' not in tool.description.lower()
        assert tool.name in controls.base.EXPERT_TOOL_NAMES


def test_only_generated_catalog_instruction_is_changed(monkeypatch,tmp_path):
    monkeypatch.setenv('AISTUDIO_API_KEY','local')
    captured=[]
    def complete(self,history,tools=None,*,tool_choice=None):
        captured.append(history)
        return {'role':'assistant','content':'Answer'}
    monkeypatch.setattr(controls.ORIGINAL_MODEL,'complete',complete)
    model=controls.NoConfidenceModel('qwen35',{'base_url':'http://localhost:1/v1','model':'Qwen3.5-9B',
        'api_key_env':'AISTUDIO_API_KEY'},600,tmp_path)
    clinical='Patient says confidence is low. Preserve this clinical statement.'
    history=[{'role':'user','content':[{'type':'text','text':clinical},
        {'type':'text','text':'Use an appropriate domain expert to obtain textual observations and confidence, with a focused query.'}]}]
    model.complete(history)
    assert captured[0][0]['content'][0]['text']==clinical
    assert 'observations and confidence' not in captured[0][0]['content'][1]['text']


def test_direct_input_has_all_original_pixels_and_no_reference_fields_and_is_not_redrawn(tmp_path,monkeypatch):
    buffer=BytesIO();Image.new('RGB',(64,64),'white').save(buffer,'PNG');raw=buffer.getvalue()
    digest=controls.base.hashlib.sha256(raw).hexdigest();requests=[];judge_calls=[]
    class Dataset:
        def image(self,*_):return raw,'.png','original.png'
    class Model:
        last_finish_reason='stop'
        def __init__(self,*_):pass
        def complete(self,history):
            requests.append(history)
            return {'role':'assistant','content':'Final diagnosis: Test diagnosis'}
    monkeypatch.setattr(controls,'ORIGINAL_MODEL',Model)
    def judge(*args):
        judge_calls.append(args)
        return {'status':'judged','score':1,'label':'equivalent'}
    monkeypatch.setattr(controls.base,'judge_answer',judge)
    config={'models':{'qwen35':{'model':'Qwen3.5-9B'}}};controls.base.write_json(tmp_path/'ama-0.json',config)
    item={'case_id':'medthink-test-000001','case':{'number':1,'question':'Clinical question',
          'clinical_history':'Clinical input','is_longitudinal':False,'imaging_findings':'HIDDEN imaging findings'},
          'reference':{'correct_answer_text':'HIDDEN reference','discussion':'HIDDEN discussion'},
          'images':[{'index':1,'sha256':digest,'modality':'CT','sub_modality':'Non-contrast CT'},
                    {'index':2,'sha256':digest,'modality':'MRI','sub_modality':'Conventional MRI'}]}
    manifest={'config_filename':'ama-0.json','endpoint':'http://localhost:1','direct_system':controls.DIRECT_SYSTEM}
    first=controls.direct_case(tmp_path,item,Dataset(),manifest,None)
    second=controls.direct_case(tmp_path,item,Dataset(),manifest,None)
    assert first==second and first['image_count']==2
    assert len(requests)==len(judge_calls)==1
    wire=json.dumps(requests[0]);assert 'HIDDEN' not in wire
    parts=requests[0][1]['content'];images=[x for x in parts if x['type']=='image_url']
    assert len(images)==2
    assert all(base64.b64decode(x['image_url']['url'].split(',',1)[1])==raw for x in images)
