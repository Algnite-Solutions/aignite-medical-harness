import json

import pytest

from scripts.medframeqa_onboarding import prepare, run_model, read
from tests.support.dataset_contracts import medframeqa
from tests.support.fakes import FakeModel


def test_pilot_reuse_and_native_eval_without_reference_mount(tmp_path, monkeypatch):
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'onboarding'
    prepare(source, root, count=2)
    reply = json.dumps({'answer': 'A', 'citations': ['frame_1','frame_2'], 'reasoning_summary': 'Synthetic colors.'})
    model = FakeModel(reply, reply)
    from scripts import medframeqa_onboarding as experiment
    monkeypatch.setattr(experiment.Model, 'from_config', lambda *a, **kw: model)
    monkeypatch.setattr(experiment.time, 'sleep', lambda _: None)
    pilot = run_model(root, 'test-model', tmp_path / 'unused.json', pilot=True)
    assert pilot['status'] == 'pilot_completed' and len(model.requests) == 1
    runtime = root / 'runs/test-model/runtime'
    assert not (runtime / 'targets.jsonl').exists()
    result = run_model(root, 'test-model', tmp_path / 'unused.json')
    assert result['status'] == 'completed' and len(model.requests) == 2
    assert result['metrics']['answer_accuracy'] == {'num': 2, 'den': 2, 'value': 1}
    assert result['metrics']['strict_output_compliance']['value'] == 1
    run_model(root, 'test-model', tmp_path / 'unused.json')
    assert len(model.requests) == 2
    assert not (runtime / 'targets.jsonl').exists()
    from scripts.medframeqa_results import snapshot
    report = snapshot(root)
    assert report['common_completed_count'] == 2
    assert report['models'][0]['is_final']
    assert report['models'][0]['completed_case_metrics']['answer_accuracy'] == result['metrics']['answer_accuracy']
    assert report['models'][0]['audit']['initial_messages_match']
    lock = read(root / 'source_cohort.json')
    assert lock['episode_ids'] == sorted(lock['candidate_ids'])[:2]
    # A changed frozen resource must block a subsequent invocation before a request.
    image = next((root / 'dataset/artifacts').rglob('*.png'))
    image.write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        run_model(root, 'test-model', tmp_path / 'unused.json')
    assert len(model.requests) == 2


def test_provenance_and_scorer_identity_remain_frozen(tmp_path, monkeypatch):
    from ama.importers.medframeqa import cohort_identity
    from ama.regression import reporting
    from ama.regression.prepare import frozen_selection
    from ama.regression.config import RegressionError
    from tests.support import REPO

    source, lock, _ = medframeqa(tmp_path, monkeypatch)
    assert 'provenance.jsonl' in cohort_identity(source)
    (source / 'provenance.jsonl').write_text((source / 'provenance.jsonl').read_text() + '\n')
    with pytest.raises(RegressionError, match='source_lock_drift'):
        frozen_selection(source, 'medframeqa', 'sample', lock)
    before = reporting.scorer_identity(REPO / 'src')
    digest = reporting.digest
    monkeypatch.setattr(reporting, 'digest', lambda path: '0' * 64 if path.name == 'medframeqa_score.py' else digest(path))
    assert reporting.scorer_identity(REPO / 'src') != before


def test_unified_cli_retains_legacy_freeze_and_records_transport_code(tmp_path, monkeypatch):
    from scripts.medframeqa import main
    from tests.support import REPO

    source, _, _ = medframeqa(tmp_path, monkeypatch)
    for options in ([], ['freeze']):
        output = tmp_path / f'lock-{len(options)}.json'
        assert main([*options, '--source', str(source), '--out', str(output), '--suite', 'sample']) == 0
    assert (tmp_path / 'lock-0.json').read_bytes() == (tmp_path / 'lock-1.json').read_bytes()
    root = tmp_path / 'prepared'
    assert main(['prepare', '--source', str(source), '--root', str(root), '--count', '2']) == 0
    model = FakeModel(*[json.dumps({'answer': 'A', 'citations': ['frame_1'], 'reasoning_summary': 'Synthetic.'})] * 2)
    model.name = 'fixture'
    from scripts import medframeqa_onboarding as experiment
    monkeypatch.setattr(experiment.Model, 'from_config', lambda *args, **kwargs: model)
    monkeypatch.setattr(experiment.time, 'sleep', lambda _: None)
    assert main(['run', '--root', str(root), '--model', 'fixture', '--config', str(tmp_path / 'unused.json')]) == 0
    batch = read(root / 'runs/fixture/batch.json')
    for name in ('src/ama/responses_model.py', 'scripts/medframeqa_batch.py'):
        from ama.regression.inputs import digest
        assert batch['settings']['code_sha256'][name] == digest(REPO / name)
    output = tmp_path / 'report.json'
    assert main(['report', '--root', str(root), '--out', str(output)]) == 0
    assert read(output)['models'][0]['completed'] == 2
