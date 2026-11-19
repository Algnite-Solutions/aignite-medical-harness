import json
import copy
import hashlib
import time
from pathlib import Path

import pytest

from ama.agent import Agent
from ama.domain_expert_tools import EXPERTS, EXPERT_TOOL_NAMES, make_domain_expert_tools
from ama.medical_tools import make_tools
from ama.tools import load_tools
from ama.web import WebApp, WebError
from ama.tool_test_checks import CASES, _result_rows
from tests.support.fakes import FakeModel, call, calls
from tests.test_image_service import endpoint
from tests.test_web_medthink import dataset


def test_registration_replaces_every_legacy_tool():
    tools=load_tools(Path(__file__).parents[1]/'src/ama/medical_tools.py')
    assert len(tools)==9 and {t.name for t in tools}==set(EXPERT_TOOL_NAMES)
    assert {t.name for t in make_tools()}==set(EXPERT_TOOL_NAMES)
    assert {c['tool'] for c in CASES}==set(EXPERT_TOOL_NAMES)
    assert all(t.on_images and t.image_delivery=='tool_only' for t in tools)
    assert not {'pubmed_search','analyze_images','paper_fulltext','clinical_trial_search'} & {t.name for t in tools}


@pytest.mark.parametrize('domain',EXPERTS)
def test_each_named_tool_calls_its_own_remote_endpoint(endpoint,domain):
    state,image,url=endpoint
    tool=next(t for t in make_domain_expert_tools(service_url=url) if t.name==domain+'_expert_with_confidence')
    tool.on_images({'image-1':image})
    args={'query':'Inspect this image.','image_ids':['image-1']}
    result=tool.invoke(json.dumps(args));value=json.loads(result.text)
    assert state['requests'][0]['path']=='/v1/experts/'+domain+'/analyze-image'
    assert value['answer'] and value['confidence']==.87
    assert value['confidence_details']['modality']==domain
    assert value['confidence_details']['routing_source']=='agent_selected_expert'
    assert 'reasoning_content' not in value and 'Private visual reasoning.' not in result.text
    assert result.metadata['reasoning_content']=='Private visual reasoning.'
    assert _result_rows(tool.name,args,value)==[value]


def test_service_cannot_substitute_another_expert(endpoint):
    state,image,url=endpoint;state['wrong_expert']=True
    tool=make_domain_expert_tools(service_url=url)[0];tool.on_images({'image-1':image})
    result=tool.invoke(json.dumps({'query':'Inspect.','image_ids':['image-1']}))
    assert 'different domain expert' in json.loads(result.text)['error']
    assert not result.evidence_ids


def test_modality_conflict_keeps_score_and_warning_visible_to_agent(endpoint):
    state,image,url=endpoint
    state['value']['confidence_details'].update(detected_modality='mri',modality_mismatch=True,
        warnings=['The selected expert still scored this answer; applicability may be outside its calibration scope.'])
    state['value']['trace']['parsing']={'mode':'markdown_sections','warnings':[]}
    tool=make_domain_expert_tools(service_url=url)[0];tool.on_images({'image-1':image})
    result=tool.invoke(json.dumps({'query':'Inspect.','image_ids':['image-1']}));value=json.loads(result.text)
    assert value['confidence']==.87 and value['confidence_details']['modality']=='ct'
    assert value['confidence_details']['detected_modality']=='mri'
    assert value['confidence_details']['modality_mismatch'] is True
    assert value['confidence_details']['warnings']
    assert result.metadata['parsing']['mode']=='markdown_sections'
    assert 'Private visual reasoning.' not in result.text


def test_expert_cache_and_images_are_isolated(endpoint):
    state,image,url=endpoint
    first,second=make_domain_expert_tools(service_url=url)[:2]
    first.on_images({'image-1':image})
    args=json.dumps({'query':'Inspect.','image_ids':['image-1']})
    first.invoke(args);first.invoke(args)
    with pytest.raises(ValueError,match='unknown'):
        second.invoke(args)
    second.on_images({'image-1':image});second.invoke(args)
    assert len(state['requests'])==2
    assert state['requests'][0]['path']!=state['requests'][1]['path']


@pytest.mark.parametrize('score',[.01,.99])
def test_agent_chooses_next_action_without_confidence_threshold(endpoint,score):
    state,image,url=endpoint
    state['value']['confidence']=score;state['value']['confidence_details']['confidence']=score
    tool=make_domain_expert_tools(service_url=url)[0];tool.on_images({'image-1':image})
    model=FakeModel(calls(call(tool.name,json.dumps({'query':'Inspect.','image_ids':['image-1']}))),
                    'My final answer.')
    agent=Agent(model,tools=[tool],max_calls=2)
    assert agent.chat('Inspect image-1.')=='My final answer.'
    assert 'Private visual reasoning.' not in json.dumps(model.requests)
    actual=json.JSONDecoder().raw_decode(next(m for m in model.requests[1][0] if m['role']=='tool')['content'])[0]
    assert actual['confidence']==score


def test_web_rejects_legacy_names_and_uses_explicit_service(tmp_path,endpoint):
    state,image,url=endpoint
    config=tmp_path/'ama.json'
    config.write_text(json.dumps({'models':{'qwen35':{'model':'Qwen3.5-9B','base_url':url+'/v1'}},
                                  'image_analysis_service':{'base_url':url}}))
    app=WebApp(config_path=config,runs_root=tmp_path/'runs',model_factory=lambda *a:FakeModel('Done.'))
    assert {t['name'] for t in app.get_config()['tools']}==set(EXPERT_TOOL_NAMES)
    for old in ['analyze_images','pubmed_search','paper_fulltext','clinical_trial_search']:
        with pytest.raises(WebError,match='工具列表无效'):
            app.create_session({'tools':[old]})
    result=app.create_session({})
    assert set(result['config']['tools'])==set(EXPERT_TOOL_NAMES)
    tools=app.sessions[result['id']].agent.tools
    assert all(t.handler.__self__.service.base_url==url for t in tools.values())


def test_medthink_tracks_domain_tool_reads_and_check_handles_raw_requests(tmp_path,endpoint,dataset):
    from ama.tool_test_checks import evaluate
    state,image,url=endpoint
    state['value']['image_sha256']=hashlib.sha256(dataset[0]['image_01']['bytes']).hexdigest()
    args={'query':'Inspect.','image_ids':['image-1']}
    first=calls(call('xray_expert_with_confidence',json.dumps(args)))
    first['reasoning_content']='Inspect the released evidence with the appropriate expert.'
    final='image-1 <evidence_quote>a focal opacity is visible.</evidence_quote>\nFinal diagnosis: Beta'
    model=FakeModel(first,{'role':'assistant','content':final,'reasoning_content':'Use the returned observations.'})
    model.last_finish_reason='stop'
    config=tmp_path/'ama.json';config.write_text(json.dumps({'models':{
        'qwen35':{'model':'Qwen3.5-9B','base_url':url+'/v1'}},'image_analysis_service':{'base_url':url}}))
    app=WebApp(config_path=config,runs_root=tmp_path/'runs',model_factory=lambda *a:model)
    report=app.medthink.start({'case_id':'medthink-test-000001','config':{
        'tools':['xray_expert_with_confidence'],'max_calls':3}})
    session=app.sessions[report['id']];assert session.completed.wait(5)
    for _ in range(100):
        finished=app.medthink.get(report['id'])
        if finished['status']!='running':break
        time.sleep(.01)
    assert finished['status']=='completed'
    assert finished['vision_tool_called'] and finished['vision_tool_enabled']
    assert finished['images_read']==['image-1'] and len(finished['unread_image_ids'])==5
    assert 'GOLD_DISCUSSION_SECRET' not in json.dumps(model.requests)
    assert 'image_url' not in json.dumps(model.requests)
    exported=app.export_session(report['id'])
    # Request-capture events accompany the existing step-start and response events.
    for step in [1,2]:
        index=next(i for i,e in enumerate(exported['trace']) if e['kind']=='model_response' and e['step']==step)
        exported['trace'].insert(index,{'kind':'model_request','step':step})
    assert all(c['passed'] for c in evaluate('xray_expert_with_confidence',args,exported))
    broken=copy.deepcopy(exported);broken['trace'].append({'kind':'model_request','step':3})
    checks=evaluate('xray_expert_with_confidence',args,broken)
    assert not next(c for c in checks if c['name']=='完整调用顺序')['passed']
