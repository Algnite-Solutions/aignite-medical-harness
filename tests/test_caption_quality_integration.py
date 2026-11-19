import json

from ama.agent import Agent
from ama.domain_expert_tools import make_domain_expert_tools
from ama.web import WebApp
from tests.support.fakes import FakeModel, call, calls
from tests.test_image_service import endpoint
from tests.test_web_medthink import dataset


def test_caption_case_passes_safe_modality_without_clinical_context(tmp_path, endpoint, dataset):
    state, image, url = endpoint
    model = FakeModel(calls(call('postprocessing_expert_with_confidence', json.dumps({
        'query': 'Inspect image-1.', 'image_ids': ['image-1']}))), 'Final diagnosis: uncertain')
    config = tmp_path / 'ama.json'
    config.write_text(json.dumps({'models': {'qwen35': {'model': 'Qwen3.5-9B', 'base_url': url + '/v1'}},
        'image_analysis_service': {'base_url': url, 'profile': 'medthink_caption_quality_v1'}}))
    app = WebApp(config_path=config, runs_root=tmp_path / 'runs', model_factory=lambda *a: model)
    report = app.medthink.start({'case_id': 'medthink-test-000001', 'config': {
        'tools': ['postprocessing_expert_with_confidence'], 'max_calls': 3}})
    assert app.sessions[report['id']].completed.wait(5)
    payload = state['requests'][0]['body']
    assert 'clinical_context' not in payload
    assert set(payload['image_metadata']) <= {'modality', 'sub_modality'}
    assert report['visual_context_flow'] == 'single_image_caption_with_safe_modality_only'
    assert 'GOLD_DISCUSSION_SECRET' not in json.dumps(payload)


def test_quality_semantics_survive_tool_and_agent_roundtrip(endpoint):
    state, image, url = endpoint
    state['value']['confidence_details'].update(target='Expected image-description quality',
        confidence_is_diagnosis_probability=False, query_policy='Fixed caption prompt')
    tool = make_domain_expert_tools(service_url=url)[0]
    tool.on_images({'image-1': image})
    model = FakeModel(calls(call(tool.name, json.dumps({'query': 'Inspect.', 'image_ids': ['image-1']}))),
        'Based on the returned description, the diagnosis remains uncertain.')
    agent = Agent(model, tools=[tool], max_calls=2)
    agent.chat('Use image-1 to assess this case.')
    result = next(m for m in model.requests[1][0] if m['role'] == 'tool')['content']
    assert 'Expected image-description quality' in result
    assert '"confidence_is_diagnosis_probability": false' in result
    assert 'Private visual reasoning.' not in result
