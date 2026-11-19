import json
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ama.image_catalog import safe_image_metadata, format_image_catalog
from ama.web import WebApp, WebError
from ama.web_search import engine
from tests.support.fakes import FakeModel
from tests.test_web_medthink import dataset


def test_catalog_only_uses_controlled_modality_labels():
    value={'modality':'CT','sub_modality':'Contrast-enhanced CT','caption':'CAPTION_SECRET',
           'title':'TITLE_SECRET','diagnosis':'DIAGNOSIS_SECRET','body_part':'ANATOMY_SECRET'}
    assert safe_image_metadata(value)=={'modality':'CT','sub_modality':'Contrast-enhanced CT'}
    text=format_image_catalog(['image-1'],{'image-1':value})
    assert 'image-1: modality=CT, sub_modality=Contrast-enhanced CT' in text
    assert 'SECRET' not in text


def test_free_text_in_label_fields_is_not_passed_through():
    value={'modality':'CT: glioblastoma','sub_modality':'MRI\nFinal diagnosis: SECRET'}
    assert safe_image_metadata(value)=={'modality':'unknown','sub_modality':'unknown'}
    assert safe_image_metadata(None)=={'modality':'unknown','sub_modality':'unknown'}


def test_medthink_maps_labels_to_evidence_ids_without_gaps_or_reference_leaks(tmp_path,dataset):
    rows=dataset
    rows[0]['image_02']=None
    for i in range(1,7):rows[0][f'image_{i:02d}_sub_modality']='Plain radiograph'
    rows[0]['image_01_modality']='CT';rows[0]['image_01_sub_modality']='Contrast-enhanced CT'
    rows[0]['image_03_modality']='MRI';rows[0]['image_03_sub_modality']='Diffusion MRI'
    rows[0]['body_part']='ANATOMY_SECRET'
    pq.write_table(pa.Table.from_pylist(rows),tmp_path/'datasets/MedThinkVQA/test.parquet')
    model=FakeModel('Done.')
    config=tmp_path/'ama.json';config.write_text(json.dumps({'models':{'qwen35':{
        'model':'Qwen3.5-9B','base_url':'http://127.0.0.1:1/v1'}}}))
    app=WebApp(config_path=config,runs_root=tmp_path/'runs',model_factory=lambda *a:model)
    report=app.medthink.start({'case_id':'medthink-test-000001'})
    session=app.sessions[report['id']];assert session.completed.wait(5)
    first=json.dumps(model.requests[0][0])
    assert 'image-1: modality=CT, sub_modality=Contrast-enhanced CT' in first
    assert 'image-2: modality=MRI, sub_modality=Diffusion MRI' in first
    assert len(report['image_mapping'])==5
    assert report['image_mapping'][1]['source_image_index']==3
    assert report['image_mapping'][1]['sub_modality']=='Diffusion MRI'
    for secret in ['ANSWER_LEAK_TITLE','ANSWER_LEAK_PATH','GOLD_CAPTION_SECRET',
                   'GOLD_DISCUSSION_SECRET','FINDINGS_SECRET','ANATOMY_SECRET','Beta']:
        assert secret not in first
    assert not any(p.get('type')=='image' for m in model.requests[0][0]
                   if isinstance(m.get('content'),list) for p in m['content'])
    assert not report['include_findings']
    for _ in range(100):
        if app.medthink.active is None:break
        time.sleep(.01)
    with pytest.raises(WebError,match='诊断泄漏'):
        app.medthink.start({'case_id':'medthink-test-000001','include_findings':True})


def test_search_uses_same_safe_catalog_without_other_case_fields():
    case={'clinical_history':'A patient with cough.','title':'TITLE_SECRET',
          'correct_answer_text':'DIAGNOSIS_SECRET','discussion':'DISCUSSION_SECRET',
          'imaging_findings':'FINDINGS_SECRET','images':[
              {'index':3,'modality':'MRI','sub_modality':'Diffusion MRI','caption':'CAPTION_SECRET'},
              {'index':7,'modality':'CT','sub_modality':'Non-contrast CT','body_part':'ANATOMY_SECRET'}]}
    text=json.dumps(engine().build_history(case,{'image-1':Path('a.png'),'image-2':Path('b.png')}))
    assert 'image-1: modality=MRI, sub_modality=Diffusion MRI' in text
    assert 'image-2: modality=CT, sub_modality=Non-contrast CT' in text
    assert 'SECRET' not in text


def test_uploads_without_source_labels_keep_plain_id_catalog():
    assert format_image_catalog(['image-1'])=='Image IDs: image-1.'
