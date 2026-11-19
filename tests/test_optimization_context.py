import json
from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'scripts'))
from medthink_optimization_data import ContextualImageClient
from ama.web_medthink import ANSWER_INSTRUCTION


def test_context_uses_first_original_input_and_controlled_metadata_only(tmp_path):
    (tmp_path/'initial_request.json').write_text(json.dumps({'payload':{'messages':[
        {'role':'system','content':'Do not forward this system string'},
        {'role':'user','content':[{'type':'text','text':'Question: diagnose. Clinical history: fever.\n\n'+ANSWER_INSTRUCTION},
            {'type':'text','text':'Catalog data for unrelated images'}]}]}}))
    class Delegate:
        base_url='http://127.0.0.1:18205'
        def analyze(self,*args,**kwargs):return args,kwargs
    session=SimpleNamespace(recorder=SimpleNamespace(run_dir=tmp_path),images={
        'image-1':{'modality':'CT','sub_modality':'Conventional CT',
                   'caption':'SECRET_DIAGNOSIS','file':'private_path','title':'secret_title'}})
    args,kwargs=ContextualImageClient(Delegate(),session).analyze('Focused query','image-1',Path('image.png'),expert_domain='ct')
    assert args[0]=='Focused query'
    assert kwargs['clinical_context']=='Question: diagnose. Clinical history: fever.'
    assert set(kwargs['image_metadata'])=={'modality','sub_modality'}
    wire=json.dumps(kwargs)
    assert 'SECRET_DIAGNOSIS' not in wire and 'private_path' not in wire and 'unrelated' not in wire
