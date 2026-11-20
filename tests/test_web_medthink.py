"""Dataset → browser HTTP → Agent/images → recorded, answer-isolated comparison."""
from io import BytesIO
import json
from hashlib import sha256
import re
from pathlib import Path
import threading
import time

from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ama.model import Model, ModelError, wire_messages
from ama.web_medthink import short_answer_comparison
from tests.support.fakes import FakeModel as BaseFakeModel, call, calls
from tests.test_web import reasoning, serve, SII_IMAGE_TOOL  # noqa: F401


class FakeModel(BaseFakeModel):
    def __init__(self, *replies):
        super().__init__(*replies)
        self.choices = []

    def complete(self, history, tools=None, *, tool_choice=None):
        self.choices.append(tool_choice)
        return super().complete(history, tools)


def inspect(image_id="image-1"):
    return calls(call(SII_IMAGE_TOOL, json.dumps({"query": "Inspect visible findings.", "image_ids": [image_id]}), f"vision-{image_id}"))


@pytest.fixture
def dataset(tmp_path):
    rows = []
    for index in range(3):
        row = {'title': f'ANSWER_LEAK_TITLE_{index}', 'CLINICAL_HISTORY': f'Patient {index} with cough.',
               'IMAGING_FINDINGS': 'FINDINGS_SECRET diagnosis', 'options': {'A': 'Alpha', 'B': 'Beta', 'C': 'Gamma', 'D': 'Delta', 'E': 'Epsilon'},
               'correct_answer': 'B', 'correct_answer_text': 'Beta', 'discussion': 'GOLD_DISCUSSION_SECRET',
               'image_count': 6, 'is_longitudinal': False, 'timepoint_count': 1, 'interval_text': ''}
        for slot in range(1, 7):
            stream = BytesIO()
            Image.new('RGB', (4, 3), (slot * 20, 83, 177)).save(stream, 'PNG')
            row[f'image_{slot:02d}'] = {'bytes': stream.getvalue(), 'path': 'ANSWER_LEAK_PATH.png'}
            row[f'image_{slot:02d}_caption'] = 'GOLD_CAPTION_SECRET'
            row[f'image_{slot:02d}_modality'] = 'X-ray'
        rows.append(row)
    folder = tmp_path / 'datasets/MedThinkVQA'
    folder.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), folder / 'test.parquet', row_group_size=2)
    return rows


def run_case(client, **overrides):
    status, run, _ = client.request('/api/medthink/runs', {'case_id': 'medthink-test-000001',
        'config': {'model': 'qwen35', 'tools': [SII_IMAGE_TOOL], 'max_calls': 4}, **overrides})
    assert status == 202, run
    return run


def settled(client, run):
    for _ in range(300):
        status, report, _ = client.request(f"/api/medthink/runs/{run['id']}")
        assert status == 200, report
        if report['status'] != 'running':
            return report
        time.sleep(.01)
    pytest.fail('MedThink job did not settle')


def test_mcq_public_options_and_final_letter_grading_without_reference_leak(serve, dataset):
    model = FakeModel(reasoning(
        'The evidence supports the second option.\nDiagnostic confidence: 0.7200\nFinal option: B'
    ))
    client = serve({'qwen35': model})
    code, options, _ = client.request('/api/medthink/cases/medthink-test-000001/options')
    assert code == 200 and options == dataset[0]['options']
    assert not {'correct_answer', 'discussion', 'title'} & options.keys()
    code, run, _ = client.request('/api/medthink/runs', {'case_id': 'medthink-test-000001',
        'task_type': 'multiple_choice', 'config': {'model': 'qwen35', 'tools': []}})
    assert code == 202
    report = settled(client, run)
    assert report['task_type'] == 'multiple_choice'
    assert report['comparison']['predicted_choice'] == 'B' and report['comparison']['correct'] is True
    request = json.dumps(model.requests[0][0])
    assert 'Diagnostic confidence: <number from 0.0000 to 1.0000>' in request
    assert report['answer'].endswith('Diagnostic confidence: 0.7200\nFinal option: B')
    assert 'Final option:' in request and 'without option letters' not in request
    for key, value in options.items():
        assert f'{key}. {value}' in request
    for secret in ['correct_answer', 'GOLD_DISCUSSION_SECRET', 'GOLD_CAPTION_SECRET', 'ANSWER_LEAK_TITLE', 'FINDINGS_SECRET']:
        assert secret not in request


def test_mcq_conflicting_final_options_are_not_guessed():
    from ama.web_medthink import choice_comparison, MCQ_ANSWER_INSTRUCTION
    ref = {'correct_answer': 'B'}
    result = choice_comparison('Final option: B\nFinal answer: C', ref)
    assert result['predicted_choice'] is None and result['correct'] is None
    assert 'Final option:' in MCQ_ANSWER_INSTRUCTION


def test_case_index_images_and_reference_are_separate_and_second_rowgroup_loads(serve, dataset):
    client = serve()
    for path in ['/medthink', '/medthink/', '/medthink.js', '/medthink.css']:
        assert client.request(path)[0] == 200
    status, listing, _ = client.request('/api/medthink/cases?q=Patient%202')
    assert status == 200 and listing['total'] == 3
    assert listing['cases'][0]['id'] == 'medthink-test-000003'
    assert 'GOLD_DISCUSSION_SECRET' not in json.dumps(listing)
    base = '/api/medthink/cases/medthink-test-000003'
    status, case, _ = client.request(base)
    assert status == 200 and case['clinical_history'] == 'Patient 2 with cough.'
    assert len(case['images']) == 6
    assert not {'correct_answer', 'discussion', 'title', 'options'} & case.keys()
    assert 'diagnosis' in case['question']
    status, raw, headers = client.request(base + '/images/6')
    assert status == 200 and headers['Content-Type'] == 'image/png'
    assert Image.open(BytesIO(raw)).size == (4, 3)
    assert client.request(base + '/images/99')[0] == 404
    status, reference, _ = client.request(base + '/reference')
    assert status == 200 and reference['correct_answer'] == 'B'
    assert reference['discussion'] == 'GOLD_DISCUSSION_SECRET'
    assert client.request('/api/medthink/cases/medthink-test-000000')[0] == 404


def test_six_image_ids_reach_agent_but_pixels_only_reach_tool_and_records_survive_restart(serve, dataset):
    model = FakeModel(inspect(), reasoning('Review the evidence.\nDiagnostic confidence: 0.7200\n最终诊断：Beta'))
    client = serve({'qwen35': model})
    run = settled(client, run_case(client))
    assert run['status'] == 'completed' and run['comparison']['correct'] is None
    assert run['image_indices'] == [1, 2, 3, 4, 5, 6]
    history, definitions = model.requests[0]
    assert model.choices == [None, None]
    serialized = json.dumps(history)
    assert 'Diagnostic confidence: <number from 0.0000 to 1.0000>' in serialized
    assert 'Final diagnosis:' in serialized
    for secret in ['ANSWER_LEAK_TITLE', 'ANSWER_LEAK_PATH', 'FINDINGS_SECRET', 'GOLD_DISCUSSION_SECRET', 'GOLD_CAPTION_SECRET', 'correct_answer', 'Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon']:
        assert secret not in serialized
    assert len([part for part in history[-1]['content'] if part['type'] == 'image']) == 0
    assert all(f'image-{i}' in serialized for i in range(1, 7))
    assert 'Image evidence catalog' in serialized
    for request_history, _ in model.requests:
        wire = json.dumps(wire_messages(request_history))
        assert 'image_url' not in wire and 'data:image/' not in wire
    assert run['image_delivery'] == 'tool_only'
    assert run['comparison']['method'] == 'manual_short_answer'
    assert run['comparison']['reference_diagnosis'] == 'Beta'
    assert run['effective_system'] == history[0]['content']
    assert run['reference']['discussion'] == 'GOLD_DISCUSSION_SECRET'
    assert len(run['source_sha256']) == 64
    status, exported, _ = client.request(f"/api/medthink/runs/{run['id']}/export")
    assert status == 200 and exported['report']['comparison']['correct'] is None
    assert exported['session']['manifest']['input_mode'] == 'medthinkvqa'
    assert exported['session']['manifest']['dataset_dir'].endswith('datasets/MedThinkVQA')
    assert any(event['kind'] == 'model_response' for event in exported['session']['trace'])
    assert 'GOLD_DISCUSSION_SECRET' not in json.dumps(exported['session']['messages'])
    assert client.request(f"/api/sessions/{run['id']}/messages", {'text': 'change the answer'})[0] == 409
    restarted = serve(runs_root=client.app.runs_root)
    assert restarted.request(f"/api/medthink/runs/{run['id']}")[1]['comparison']['correct'] is None
    assert restarted.request(f"/api/medthink/runs/{run['id']}/export")[0] == 200


def test_direct_image_selection_does_not_restrict_tool_access(serve, dataset):
    model = FakeModel(inspect('image-5'), reasoning('最终诊断：Alpha'))
    expert = FakeModel(reasoning('Visible image five.'))
    client = serve({'qwen35': model, 'qwen35-b': expert})
    run = settled(client, run_case(client, agent_image_indices=[6, 2], instruction='Compare these views.'))
    assert run['comparison']['correct'] is None
    assert run['comparison']['predicted_diagnosis'] == 'Alpha'
    assert run['agent_image_indices'] == [2, 6] and run['image_indices'] == [1, 2, 3, 4, 5, 6]
    assert [row['source_image_index'] for row in run['image_mapping'] if row['sent_to_agent']] == [2, 6]
    history = model.requests[0][0]
    assert 'FINDINGS_SECRET' not in json.dumps(history) and 'Compare these views.' in json.dumps(history)
    direct = [Path(part['path']).read_bytes() for part in history[-1]['content'] if part['type'] == 'image']
    assert direct == [dataset[0][f'image_{slot:02d}']['bytes'] for slot in [2, 6]]
    export = client.request(f"/api/sessions/{run['id']}/export")[1]
    result = next(event for event in export["trace"] if event["kind"] == "tool_result")
    assert result["metadata"]["images"][0]["sha256"] == sha256(dataset[0]["image_05"]["bytes"]).hexdigest()
    assert run['images_read'] == ['image-5'] and run['unread_image_ids'] == ['image-1', 'image-3', 'image-4']


def test_dataset_images_are_released_to_real_visual_tool_loop(serve, dataset):
    main = FakeModel(inspect('image-2'), inspect('image-5'),
                     reasoning('最终诊断：Beta'))
    expert = FakeModel(reasoning('A uniformly colored test image.'), reasoning('A complementary view.'))
    client = serve({'qwen35': main, 'qwen35-b': expert})
    run = settled(client, run_case(client, config={'model': 'qwen35', 'tools': [SII_IMAGE_TOOL]}))
    assert run['status'] == 'completed' and len(main.requests) == 3 and len(expert.requests) == 2
    assert run['config']['max_calls'] == 32
    assert run['images_read'] == ['image-2', 'image-5']
    initial_prompt = '\n'.join(part['text'] for part in main.requests[0][0][-1]['content'] if part['type'] == 'text')
    assert 'Choose views based on the question' in initial_prompt
    assert re.findall(r'image_ids=\["([^"]+)"\]', initial_prompt) == ['image-N']
    assert 'Replace N with an integer from 1 to 6 (inclusive)' in initial_prompt
    for history, _ in expert.requests:
        assert any(part['type'] == 'image' for part in history[-1]['content'])
    for history, _ in main.requests:
        assert 'image_url' not in json.dumps(wire_messages(history))
    exported = client.request(f"/api/medthink/runs/{run['id']}/export")[1]
    assert any(event['kind'] == 'tool_result' for event in exported['session']['trace'])


@pytest.mark.parametrize('indices', [None, [True], [0], [7], [1, 1], ['1']])
def test_invalid_image_selection_never_starts_model(serve, dataset, indices):
    model = FakeModel(reasoning('unused'))
    client = serve({'qwen35': model})
    status, _, _ = client.request('/api/medthink/runs', {'case_id': 'medthink-test-000001', 'agent_image_indices': indices})
    assert status == 400 and not model.requests
    assert not client.app.medthink.list_runs()['runs']


def test_clearing_previews_keeps_ids_and_tool_can_read_exact_image(serve, dataset):
    model = FakeModel(inspect('image-6'), reasoning('最终诊断：证据不足'))
    expert = FakeModel(reasoning('Visible test image.'))
    client = serve({'qwen35': model, 'qwen35-b': expert})
    run = settled(client, run_case(client, agent_image_indices=[]))
    assert run['status'] == 'completed' and run['tool_policy'] == 'autonomous'
    assert run['tool_requirement_met'] is None and len(run['image_mapping']) == 6
    assert run['images_read'] == ['image-6'] and len(run['unread_image_ids']) == 5
    assert model.choices == [None, None] and run['config']['tools'] == [SII_IMAGE_TOOL]
    history, definitions = model.requests[0]
    assert definitions[0]['function']['name'] == SII_IMAGE_TOOL
    assert all(f'image-{i}' in json.dumps(history) for i in range(1, 7))
    assert '首次响应必须调用' not in history[0]['content']
    assert 'image_url' not in json.dumps(wire_messages(history))
    export = client.request(f"/api/sessions/{run['id']}/export")[1]
    result = next(event for event in export["trace"] if event["kind"] == "tool_result")
    assert result["metadata"]["images"][0]["sha256"] == sha256(dataset[0]["image_06"]["bytes"]).hexdigest()


@pytest.mark.parametrize('indices', [[], [1]])
def test_exact_request_is_available_while_provider_waits_and_survives_failure(serve, dataset, monkeypatch, indices):
    import urllib.request
    entered, release = threading.Event(), threading.Event()
    requests = []

    def blocked_provider(request, timeout):
        requests.append(json.loads(request.data))
        entered.set()
        assert release.wait(5)
        raise ModelError('provider unavailable')

    monkeypatch.setattr(urllib.request, 'urlopen', blocked_provider)
    client = serve()
    client.app.model_factory = Model
    try:
        started = run_case(client, agent_image_indices=indices, instruction='EXTRA_INPUT_SENTINEL')
        assert entered.wait(2)
        run = client.request(f"/api/medthink/runs/{started['id']}")[1]
        assert run['status'] == 'running'
        capture = run['initial_request']
        assert capture['payload'] == requests[0]
        assert capture['endpoint'].endswith('/v1/chat/completions')
        payload = capture['payload']
        assert payload['messages'][0]['content'] == run['effective_system']
        assert 'EXTRA_INPUT_SENTINEL' in json.dumps(payload)
        assert 'GOLD_DISCUSSION_SECRET' not in json.dumps(payload)
        assert 'web-test-key-must-not-be-exposed' not in json.dumps(capture)
        assert payload['chat_template_kwargs']['enable_thinking']
        assert not re.search(r"[\u4e00-\u9fff]", json.dumps(payload, ensure_ascii=False))
        assert 'Answer in English by default' in payload['messages'][0]['content']
        system = payload['messages'][0]['content']
        assert 'Original images are not provided by default' in system
        assert 'direct attachments' not in system
        assert all(name not in system for name in ('analyze_images', 'pubmed_search', 'paper_fulltext', 'clinical_trial_search'))
        assert 'tool_choice' not in payload
        assert 'image-1' in json.dumps(payload['messages'])
        assert payload['tools'] == run['tool_definitions']
        assert len([part for part in payload['messages'][-1]['content'] if part['type'] == 'image_url']) == len(indices)
        assert json.loads((Path(run['run_dir']) / 'initial_request.json').read_text()) == capture
        events = client.request(f"/api/sessions/{run['id']}")[1]['events']
        assert any(event['kind'] == 'model_request' and event['payload'] == payload for event in events)
        assert not any(event['kind'] == 'model_response' for event in events)
    finally:
        release.set()
    run = settled(client, started)
    assert run['status'] == 'failed'
    restarted = serve(runs_root=client.app.runs_root)
    exported = restarted.request(f"/api/medthink/runs/{run['id']}/export")[1]
    assert exported['report']['initial_request']['payload'] == requests[0]
    assert any(event['kind'] == 'model_request' for event in exported['session']['trace'])


@pytest.mark.parametrize('text', ['Final diagnosis: Beta', '**Final diagnosis: Beta**', '最终诊断：Beta', '**最终诊断：Beta**', '诊断考虑贝塔病', '最终诊断：Alpha'])
def test_short_answer_never_uses_text_match_as_medical_grading(text):
    comparison = short_answer_comparison(text, {'correct_answer_text': 'Beta'})
    assert comparison['correct'] is None
    assert comparison['method'] == 'manual_short_answer'
    assert comparison['reference_diagnosis'] == 'Beta'


def test_diagnosis_heading_is_not_mistaken_for_a_second_final_diagnosis():
    result = short_answer_comparison('**最终诊断：**\n**Alpha**\n解释\n最终诊断：Alpha。', {'correct_answer_text': 'Beta'})
    assert result['predicted_diagnosis'] == 'Alpha。' and result['correct'] is None
    english = short_answer_comparison('**Final diagnosis:**\n**Alpha**\nExplanation.\nFinal diagnosis: Alpha.', {'correct_answer_text': 'Beta'})
    assert english['predicted_diagnosis'] == 'Alpha.'


@pytest.mark.parametrize('line', [
    '## Final diagnosis: Neurocysticercosis',
    '### **Final Diagnosis: Neurocysticercosis**',
    '## **Final diagnosis: Neurocysticercosis**',
    '# Final diagnosis: Neurocysticercosis',
    '###### Final diagnosis: Neurocysticercosis',
    '  ### 最终诊断：Neurocysticercosis  ',
    '## Final diagnosis: \nNeurocysticercosis',
    '### **Final diagnosis:**\n\n**Neurocysticercosis**',
])
def test_final_diagnosis_accepts_markdown_heading_without_using_reference(line):
    for gold in ('Unrelated disease', 'Neurocysticercosis'):
        result = short_answer_comparison(line, {'correct_answer_text': gold})
        assert result['predicted_diagnosis'] == 'Neurocysticercosis'


@pytest.mark.parametrize('answer', [
    '## Differential diagnosis: Alpha',
    '## Most likely diagnosis: Alpha',
    'In this example, Final diagnosis: Alpha',
    '### **Final diagnosis:**\n## Evidence\nAlpha',
    'Final diagnosis:\n**Evidence:**\nAlpha',
    'Final diagnosis:\n- Alpha',
    'Final diagnosis:',
    '',
])
def test_heading_support_does_not_guess_or_fill_missing_final_diagnosis(answer):
    result = short_answer_comparison(answer, {'correct_answer_text': 'Alpha'})
    assert result['predicted_diagnosis'] is None


@pytest.mark.parametrize('enabled', [True, False])
def test_image_tool_can_be_disabled_and_reading_is_not_forced(serve, dataset, enabled):
    client = serve({'qwen35': FakeModel(reasoning('最终诊断：Beta'))})
    report = settled(client, run_case(client, config={'tools': [SII_IMAGE_TOOL] if enabled else [], 'max_calls': 1}))
    assert report['status'] == 'completed' and report['tool_requirement_met'] is None
    assert report['vision_tool_enabled'] is enabled and not report['vision_tool_called']
    assert report['images_read'] == [] and len(report['unread_image_ids']) == 6
    exported = client.request(f"/api/medthink/runs/{report['id']}/export")[1]
    messages = exported['session']['messages']['session']
    assert 'image-6' in json.dumps(messages) and 'image_url' not in json.dumps(wire_messages(messages))
    if not enabled:
        assert 'Image inspection is unavailable' in json.dumps(messages)


def test_failed_model_is_unscored_and_duplicate_running_case_is_rejected(serve, dataset):
    entered, release = threading.Event(), threading.Event()
    class BlockingModel(FakeModel):
        def complete(self, history, tools=None, *, tool_choice=None):
            entered.set()
            assert release.wait(5)
            raise ModelError('connection failed')
    client = serve({'qwen35': BlockingModel()})
    try:
        run = run_case(client)
        assert entered.wait(2)
        assert client.request('/api/medthink/runs', {'case_id': 'medthink-test-000001'})[0] == 409
    finally:
        release.set()
    report = settled(client, run)
    assert report['status'] == 'failed' and report['comparison'] is None
    assert 'connection failed' in report['error']


def test_missing_dataset_does_not_break_other_ui_pages(serve):
    client = serve()
    assert client.request('/api/medthink/cases')[0] == 404
    assert client.request('/api/config')[0] == 200
