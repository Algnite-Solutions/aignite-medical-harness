import json
import shutil

import pytest

from ama.data import load_dataset
from ama.importers.medframeqa import import_medframeqa, score_medframeqa
from tests.support.dataset_contracts import medframeqa


def test_order_secrecy_repeatability_and_denominator(tmp_path, monkeypatch):
    source, lock, _ = medframeqa(tmp_path, monkeypatch)
    repeat = tmp_path / 'repeat'
    import_medframeqa(tmp_path / 'raw', repeat)
    assert (source / 'episodes.jsonl').read_bytes() == (repeat / 'episodes.jsonl').read_bytes()
    ds = load_dataset(source, with_targets=True)
    ep = ds.episodes[0]
    assert [e.id for e in ep.turns[0].evidence] == ['frame_1', 'frame_2']
    assert ep.turns[0].evidence[0].file != ep.turns[0].evidence[1].file
    public = (source / 'episodes.jsonl').read_text() + (source / 'instructions.txt').read_text()
    assert 'SECRET' not in public and 'PRIVATE-EXPLANATION' not in public
    assert 'correct_answer' not in public and 'reasoning_chain' not in public
    ds.episodes = [ep]
    for answer, expected in [('A', 1), ('B', 0), ('A or B', 0), ('Red then blue', 0), (None, 0)]:
        rows = {ep.id: [{'turn_id': 't1', 'decision': {'answer': answer}}]}
        metrics = score_medframeqa(ds, rows)['aggregate']
        assert metrics['answer_accuracy'] == {'num': expected, 'den': 1, 'value': expected}
    rows[ep.id] *= 2
    assert score_medframeqa(ds, rows)['aggregate']['valid_answer_rate']['num'] == 0
    assert score_medframeqa(ds, {})['aggregate']['answer_accuracy']['den'] == 1
    ds.targets[ep.id].turns['t1']['answer'] = 'Z'
    with pytest.raises(ValueError, match='reference'):
        score_medframeqa(ds, {})


@pytest.mark.parametrize('mutation', ['missing_image', 'bad_image', 'duplicate_id', 'empty_question', 'bad_options', 'bad_answer'])
def test_rejects_corrupt_source_atomically(tmp_path, monkeypatch, mutation):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ama.importers.pathvqa import _sha_file
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    raw = tmp_path / 'raw'; path = raw / 'test.parquet'
    rows = pq.read_table(path).to_pylist()
    if mutation == 'missing_image': rows[0]['image_2'] = None
    if mutation == 'bad_image': rows[0]['image_1']['bytes'] = b'broken'
    if mutation == 'duplicate_id': rows[0]['question_id'] = rows[1]['question_id']
    if mutation == 'empty_question': rows[0]['question'] = ''
    if mutation == 'bad_options': rows[0]['options'] = ['x', 'x']
    if mutation == 'bad_answer': rows[0]['correct_answer'] = 'Z'
    pq.write_table(pa.Table.from_pylist(rows), path)
    manifest = json.loads((raw / 'snapshot_manifest.json').read_text())
    manifest['files'][0]['sha256'] = _sha_file(path)
    (raw / 'snapshot_manifest.json').write_text(json.dumps(manifest))
    out = tmp_path / 'rejected'
    with pytest.raises((ValueError, OSError)):
        import_medframeqa(raw, out)
    assert not out.exists()


def test_frozen_full_and_drift(tmp_path, monkeypatch):
    from ama.importers.medframeqa import freeze_cohort
    from ama.regression.prepare import frozen_selection
    from ama.regression.config import RegressionError
    source, sample, _ = medframeqa(tmp_path, monkeypatch)
    full = tmp_path / 'full.json'
    freeze_cohort(source, full, suite='full')
    ds, selected, _, _, _ = frozen_selection(source, 'medframeqa', 'full', full)
    assert [ep.id for ep in selected] == sorted(ds.info.splits['test'])
    changed = json.loads(sample.read_text())
    changed['episode_ids'].reverse()
    sample.write_text(json.dumps(changed))
    with pytest.raises(RegressionError, match='source_scope_invalid'):
        frozen_selection(source, 'medframeqa', 'sample', sample)
    (source / 'targets.jsonl').write_text((source / 'targets.jsonl').read_text() + '\n')
    with pytest.raises(RegressionError, match='source_lock_drift'):
        frozen_selection(source, 'medframeqa', 'full', full)


def test_real_release_six_options_and_f_reference(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ama.importers.pathvqa import _sha_file
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    raw = tmp_path / 'raw'; path = raw / 'test.parquet'
    rows = pq.read_table(path).to_pylist()
    rows[0]['options'] = [f'Original option {i}' for i in range(9)]
    rows[0]['correct_answer'] = 'F'
    pq.write_table(pa.Table.from_pylist(rows), path)
    manifest = json.loads((raw / 'snapshot_manifest.json').read_text())
    manifest['files'][0]['sha256'] = _sha_file(path)
    (raw / 'snapshot_manifest.json').write_text(json.dumps(manifest))
    out = tmp_path / 'nine-options'; import_medframeqa(raw, out)
    ds = load_dataset(out, with_targets=True)
    ep = next(ep for ep in ds.episodes if ds.targets[ep.id].turns['t1']['answer']=='F')
    ds.episodes = [ep]
    assert 'I. Original option 8' in ep.turns[0].observation
    result = score_medframeqa(ds, {ep.id: [{'turn_id':'t1','decision':{'answer':'F'}}]})
    assert result['aggregate']['answer_accuracy']['value'] == 1
