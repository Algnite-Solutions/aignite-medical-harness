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
