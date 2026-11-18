import json
from pathlib import Path

import pytest

from ama.data import load_dataset
from ama.importers.medxpertqa_mm import import_medxpertqa_mm, score, freeze_cohort
from tests.support.dataset_contracts import medxpertqa_mm


def test_mapping_failures_and_denominator(tmp_path, monkeypatch):
    source, lock, _ = medxpertqa_mm(tmp_path, monkeypatch, test_count=1)
    ds = load_dataset(source, with_targets=True)
    ep = ds.episodes[0]
    assert [e.file for e in ep.turns[0].evidence[1:]] == ['artifacts/two.jpeg', 'artifacts/one.jpeg']
    visible = (source / 'episodes.jsonl').read_text()
    assert 'label' not in visible and 'medical_task' not in visible
    predictions = {ep.id: [{'turn_id': 't1', 'output_validation': {'strict_compliance': True}, 'decision': {'turn_id': 't1', 'answer': {'choice': 'B'}, 'citations': []}}]}
    result = score(ds, predictions)['aggregate']
    assert result['accuracy'] == {'num': 1, 'den': 2, 'value': .5}
    assert result['ama_format_rate']['num'] == 1
    for answer in (None, {'choice': 'Z'}, 'The answer is B', {'choice': 'B', 'extra': 'B'}):
        predictions[ep.id][0]['decision']['answer'] = answer
        assert score(ds, predictions)['aggregate']['accuracy']['num'] == 0
    with pytest.raises(FileExistsError):
        import_medxpertqa_mm(tmp_path / 'raw', source, source_lock=tmp_path / 'raw/source.lock.json')
    (tmp_path / 'raw/MM/test.jsonl').write_text('{}')
    with pytest.raises(ValueError, match='drift'):
        import_medxpertqa_mm(tmp_path / 'raw', tmp_path / 'broken', source_lock=tmp_path / 'raw/source.lock.json')
    assert not (tmp_path / 'broken').exists()


def test_cohort_rebuild_and_drift(tmp_path, monkeypatch):
    from ama.regression.prepare import prepare_bundle
    from ama.regression.config import RegressionError
    source, lock, _ = medxpertqa_mm(tmp_path, monkeypatch, test_count=200)
    a, b = tmp_path / 'a.json', tmp_path / 'b.json'
    freeze_cohort(source, a, suite='full'); freeze_cohort(source, b, suite='full')
    assert a.read_bytes() == b.read_bytes()
    subset = tmp_path / 'test150.json'
    freeze_cohort(source, subset, suite='test150')
    pool = json.loads(a.read_text())['episode_ids']
    import hashlib
    expected = sorted(pool, key=lambda eid: (hashlib.sha256(('42:' + eid).encode()).hexdigest(), eid))[:150]
    assert json.loads(subset.read_text())['episode_ids'] == expected
    (source / 'artifacts/one.jpeg').write_bytes(b'corrupt')
    with pytest.raises(RegressionError, match='drift'):
        prepare_bundle(source=source, out=tmp_path / 'prepared', benchmark='medxpertqa-mm', suite='sample', source_lock=lock)


def test_wire_declares_actual_image_bytes_without_reencoding(tmp_path):
    import base64
    from PIL import Image
    from ama.model import wire_messages
    first, second = tmp_path / 'mislabeled.jpeg', tmp_path / 'normal.jpeg'
    Image.new('RGB', (4, 4), 'red').save(first, format='PNG')
    Image.new('RGB', (4, 4), 'blue').save(second, format='JPEG')
    history = [{'role': 'user', 'content': [{'type': 'image', 'path': str(p)} for p in (first, second)]}]
    parts = wire_messages(history)[0]['content']
    for part, path, mime in zip(parts, (first, second), ('image/png', 'image/jpeg')):
        header, data = part['image_url']['url'].split(',', 1)
        assert header == 'data:' + mime + ';base64'
        assert base64.b64decode(data) == path.read_bytes()
