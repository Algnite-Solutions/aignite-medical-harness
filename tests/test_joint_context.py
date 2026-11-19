import json
from types import SimpleNamespace
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from medthink_joint_context import JointCaseImageClient
from medthink_expert_controls import strip_tool_confidence
from ama.tools import ToolResult

def test_all_context_released_without_reference_metadata(tmp_path):
    (tmp_path/'initial_request.json').write_text(json.dumps({'payload':{'messages':[{'role':'user','content':'Clinical history: pain.'}]}}))
    images={'image-1':{'file':str(tmp_path/'one.png'),'modality':'MRI','title':'secret-title'},
            'image-2':{'file':str(tmp_path/'two.png'),'modality':'CT','sub_modality':'CT','diagnosis':'secret-diagnosis'}}
    class Service:
        base_url='http://127.0.0.1:8206'
        def analyze(self,*args,**kwargs):self.args=args;self.kwargs=kwargs;return {'answer':'ok'}
    service=Service();session=SimpleNamespace(images=images,recorder=SimpleNamespace(run_dir=tmp_path))
    client=JointCaseImageClient(service,session)
    assert client.analyze('Describe the primary image','image-1',tmp_path/'one.png',expert_domain='mri')=={'answer':'ok'}
    assert service.kwargs['context_images'][0]['image_id']=='image-2'
    assert service.kwargs['clinical_context']=='Clinical history: pain.'
    assert 'secret' not in json.dumps(service.kwargs)
    assert service.kwargs['expert_domain']=='mri'

def test_blind_control_keeps_identical_context_provenance():
    payload={'answer':'A','analysis':'B','confidence':.8,'context_image_ids':['image-2'],
             'context_image_sha256':{'image-2':'a'*64},'image_context_sha256':'b'*64}
    result=strip_tool_confidence(ToolResult(json.dumps(payload),metadata={'status':'completed'}))
    value=json.loads(result.text)
    assert 'confidence' not in value
    assert value['context_image_ids']==payload['context_image_ids']
    assert value['context_image_sha256']==payload['context_image_sha256']
    assert value['image_context_sha256']==payload['image_context_sha256']
