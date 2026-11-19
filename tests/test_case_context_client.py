from types import SimpleNamespace
from ama.image_service import CaseContextImageClient


def test_bound_context_contains_only_public_prompt_and_safe_metadata():
    calls = []
    delegate = SimpleNamespace(base_url='http://127.0.0.1:8205',
        analyze=lambda *a, **k: calls.append((a, k)) or {'answer': 'A'})
    client = CaseContextImageClient(delegate, 'Public history\nA. Disease\nB. Other disease',
        {'image-1': {'modality': 'CT', 'sub_modality': 'Non-contrast CT', 'caption': 'PRIVATE'}})
    assert client.analyze('Focused query', 'image-1', '/tmp/image.jpg', expert_domain='ct')['answer'] == 'A'
    assert calls[0][1]['clinical_context'].startswith('Public history')
    assert calls[0][1]['image_metadata'] == {'modality': 'CT', 'sub_modality': 'Non-contrast CT'}
    assert 'PRIVATE' not in str(calls)
