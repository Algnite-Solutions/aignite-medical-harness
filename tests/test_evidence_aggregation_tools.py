import json
from pathlib import Path
from unittest.mock import patch
import pytest
from ama.evidence_aggregation_tools import EvidenceRegistry, make_evidence_aggregator, EvidenceAggregationApp, NAME, GUIDANCE
from ama.tools import Tool, ToolResult
from ama.image_analysis_tools import SII_IMAGE_TOOL


def make_tool():
    value={'request_id':'real-request','answer':'Observed mass.','analysis':'Image analysis.',
           'confidence':.8,'image_ids':['image-1'],'image_sha256':'0'*64,'model':'Qwen3.5-9B',
           'confidence_details':{'scope':'experimental_transfer'}}
    return Tool(SII_IMAGE_TOOL,'',{},
        lambda **kw:ToolResult(json.dumps(value),metadata={'status':'completed'}))


def test_registry_preserves_answers_and_binds_scores():
    registry=EvidenceRegistry();tool=registry.wrap(make_tool())
    original=tool.invoke('{"query":"test", "image_ids":["image-1"]}')
    visible=json.loads(original.text)
    assert visible['evidence_id']=='E1' and visible['answer']=='Observed mass.'
    assert registry.snapshot()[0]['source_request_id']=='real-request'
    assert registry.snapshot()[0]['confidence']==.8
    tool.invoke('{"query":"test", "image_ids":["image-1"]}')
    assert len(registry.snapshot())==1
    data=registry.snapshot();data[0]['confidence']=0
    assert registry.snapshot()[0]['confidence']==.8


def test_tool_schema_never_accepts_trusted_records():
    tool=make_evidence_aggregator(EvidenceRegistry(),'http://localhost:9999')
    assert tool.name==NAME
    assert set(tool.parameters['properties'])=={'hypotheses','evidence_list'}
    assert 'confidence' not in tool.parameters['properties']['evidence_list']['items']['properties']


def test_app_does_not_mutate_shared_payload(tmp_path, monkeypatch):
    monkeypatch.setenv('AISTUDIO_API_KEY','local-test')
    from ama.web import DEFAULT_SYSTEM
    cfg=tmp_path/'ama.json'
    cfg.write_text(json.dumps({'models':{'qwen35':{'base_url':'http://localhost:9999/v1','model':'test','api_key_env':'AISTUDIO_API_KEY'}},
                              'image_analysis_service':{'base_url':'http://localhost:9999'},
                              'evidence_aggregation_service':{'base_url':'http://localhost:9998'}}))
    payload={'model':'qwen35','tools':[SII_IMAGE_TOOL],'system':DEFAULT_SYSTEM}
    app=EvidenceAggregationApp(cfg,tmp_path/'runs')
    a=app.create_session(payload);b=app.create_session(payload)
    assert len(payload['tools'])==1 and NAME not in payload['tools']
    for snap in (a,b):
        session=app.sessions[snap['id']]
        assert len(session.agent.tools)==2 and session.config['tools'][-1]==NAME
        assert GUIDANCE in session.agent.history[0]['content']
        assert session.evidence_registry.snapshot()==[]
