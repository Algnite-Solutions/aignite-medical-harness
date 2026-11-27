import hashlib
import json
import shutil

import pytest

from ama.data import load_dataset
from ama.importers.medframeqa import import_medframeqa
from ama.medframeqa_score import score_medframeqa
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
    from ama.regression.inputs import digest as _sha_file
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
    from ama.regression.inputs import digest as _sha_file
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


def test_real_demo_runs_with_original_ordered_images_and_standard_eval(tmp_path, monkeypatch):
    from ama.cli import main
    from ama.data import validate_dataset
    from tests.support import REPO
    from tests.support.fakes import FakeModel

    root = REPO / 'datasets/medframeqa_demo'
    assert validate_dataset(root) == []
    public = load_dataset(root)
    full = load_dataset(root, with_targets=True)
    report = json.loads((root / 'import_report.json').read_text())
    ids = [episode.id for episode in public.episodes]
    assert report['repository'] == 'SuhaoYu1020/MedFrameQA'
    assert report['revision'] == '96083ae9405b2fdb687005c65902f2ee3d7c9f12'
    assert public.info.splits == {'test': ids}
    assert ids == report['selection']['episode_ids']
    assert [len(ep.turns[0].evidence) for ep in public.episodes] == [2, 3, 5]
    assert public.targets == {} and public.eval_config is None
    replies = []
    for ep, record in zip(public.episodes, report['episodes'], strict=True):
        assert ep.id == record['episode_id']
        for evidence, origin in zip(ep.turns[0].evidence, record['images'], strict=True):
            assert evidence.id == origin['evidence_id']
            assert evidence.file == origin['file']
            assert hashlib.sha256((root / evidence.file).read_bytes()).hexdigest() == origin['sha256']
        replies.append(json.dumps({
            'answer': full.targets[ep.id].turns['t1']['answer'],
            'citations': [e.id for e in ep.turns[0].evidence],
            'reasoning_summary': 'Offline replay of the published reference label.',
        }))
    model = FakeModel(*replies)
    monkeypatch.setattr('ama.cli._load_dotenv', lambda: None)
    monkeypatch.setattr('ama.cli.Model.from_config', lambda *args, **kwargs: model)
    assert main(['run', str(root), '--model', 'offline-test', '--split', 'test',
                 '--runs-root', str(tmp_path)]) == 0
    for ep, (history, _) in zip(public.episodes, model.requests, strict=True):
        assert len(history) == 2
        parts = history[1]['content']
        assert [p['path'] for p in parts if p['type'] == 'image'] == [
            str(root / ev.file) for ev in ep.turns[0].evidence]
        visible = json.dumps(history)
        assert 'correct_answer' not in visible and 'reasoning_chain' not in visible
        assert 'source_file' not in visible and 'import_report' not in visible
    run = next(tmp_path.iterdir())
    assert main(['eval', str(run)]) == 0
    result = json.loads((run / 'metrics.json').read_text())['scored']['aggregate']
    for name in ('answer_accuracy', 'valid_answer_rate', 'strict_output_compliance'):
        assert result[name] == {'num': 3, 'den': 3, 'value': 1.0}
