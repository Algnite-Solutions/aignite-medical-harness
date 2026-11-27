import json
from pathlib import Path

import pytest

from scripts.medframeqa import prepare, run_model, read
from tests.support.dataset_contracts import medframeqa
from tests.support.fakes import FakeModel


def test_pilot_reuse_and_native_eval_without_reference_mount(tmp_path, monkeypatch):
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'onboarding'
    prepare(source, root, count=2)
    reply = json.dumps({'answer': 'A', 'citations': ['frame_1','frame_2'], 'reasoning_summary': 'Synthetic colors.'})
    model = FakeModel(reply, reply)
    from scripts import medframeqa as experiment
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
    from scripts.medframeqa import snapshot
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
    from scripts import medframeqa as experiment
    monkeypatch.setattr(experiment.Model, 'from_config', lambda *args, **kwargs: model)
    monkeypatch.setattr(experiment.time, 'sleep', lambda _: None)
    assert main(['run', '--root', str(root), '--model', 'fixture', '--config', str(tmp_path / 'unused.json')]) == 0
    batch = read(root / 'runs/fixture/batch.json')
    for name in ('src/ama/responses_model.py', 'scripts/medframeqa.py'):
        from ama.regression.inputs import digest
        assert batch['settings']['code_sha256'][name] == digest(REPO / name)
    output = tmp_path / 'report.json'
    assert main(['report', '--root', str(root), '--out', str(output)]) == 0
    assert read(output)['models'][0]['completed'] == 2


def test_inference_never_opens_evaluator_resources(tmp_path, monkeypatch):
    from scripts import medframeqa as experiment

    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'isolated'
    prepare(source, root, count=2)
    model = FakeModel(*[json.dumps({'answer': 'A', 'citations': [], 'reasoning_summary': 'Fixture.'})] * 2)
    monkeypatch.setattr(experiment.Model, 'from_config', lambda *a, **kw: model)
    monkeypatch.setattr(experiment.time, 'sleep', lambda _: None)
    original_open, original_eval = Path.open, experiment._eval_run
    scoring = False

    def guarded_open(path, *args, **kwargs):
        if not scoring:
            assert path.name not in {'targets.jsonl', 'eval.json', 'provenance.jsonl', 'scoring-lock.json'}
        return original_open(path, *args, **kwargs)

    def evaluate(run):
        nonlocal scoring
        assert len(model.requests) == 2
        scoring = True
        try:
            return original_eval(run)
        finally:
            scoring = False

    monkeypatch.setattr(Path, 'open', guarded_open)
    monkeypatch.setattr(experiment, '_eval_run', evaluate)
    assert run_model(root, 'fixture', tmp_path / 'unused.json')['status'] == 'completed'


@pytest.mark.parametrize('tamper', ['question', 'instructions', 'messages'])
def test_frozen_source_rejects_joint_projection_and_history_tampering(tmp_path, monkeypatch, tamper):
    from scripts import medframeqa as experiment
    from ama.regression.inputs import digest

    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'tampered'
    prepare(source, root, count=2)
    model = FakeModel(*[json.dumps({'answer': 'A', 'citations': [], 'reasoning_summary': 'Fixture.'})] * 2)
    model.name = 'fixture'
    monkeypatch.setattr(experiment.Model, 'from_config', lambda *a, **kw: model)
    monkeypatch.setattr(experiment.time, 'sleep', lambda _: None)
    run_model(root, 'fixture', tmp_path / 'unused.json', pilot=True)
    prepared = root / 'processed/ama-evaluation/medframeqa/full/inputs'
    runtime = root / 'runs/fixture/runtime'
    batch = read(root / 'runs/fixture/batch.json')
    native = Path(next(iter(batch['runs'].values())))
    if tamper == 'messages':
        messages = read(native / 'messages.json')
        messages[next(iter(messages))][1]['content'] = 'Altered question and options'
        (native / 'messages.json').write_text(json.dumps(messages))
    else:
        name = 'episodes.jsonl' if tamper == 'question' else 'instructions.txt'
        if tamper == 'question':
            rows = [json.loads(line) for line in (prepared / name).read_text().splitlines()]
            rows[0]['turns'][0]['observation'] = 'Altered question and options'
            payload = ''.join(json.dumps(row) + '\n' for row in rows)
        else:
            payload = 'Altered instructions'
        for projection in (prepared, runtime):
            (projection / name).chmod(0o600)
            (projection / name).write_text(payload)
        # Updating the mutable input lock as well must not create a new trust anchor.
        lock = read(prepared / 'input-lock.json')
        lock['files'][name] = digest(prepared / name)
        (prepared / 'input-lock.json').chmod(0o600)
        (prepared / 'input-lock.json').write_text(json.dumps(lock))
        with pytest.raises(ValueError, match='frozen source'):
            run_model(root, 'fixture', tmp_path / 'unused.json')
    with pytest.raises(ValueError, match='frozen source|actual system/question'):
        experiment.snapshot(root)
    assert len(model.requests) == 1


def test_sigint_stops_active_request_and_remaining_models(tmp_path, monkeypatch):
    import signal
    import subprocess
    import sys
    import time
    from tests.support import REPO

    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'interrupt'
    prepare(source, root, count=2)
    marker = tmp_path / 'request-started'
    code = '''
import sys, time
from pathlib import Path
from scripts import medframeqa as task
from tests.support.fakes import FakeModel
class WaitingModel(FakeModel):
    def complete(self, history, tools=None):
        Path(sys.argv[2]).write_text('started')
        time.sleep(60)
task.Model.from_config = lambda *a, **kw: WaitingModel()
raise SystemExit(task.main(['run', '--root', sys.argv[1], '--model', 'fixture',
                           '--model', 'unstarted', '--config', 'unused.json']))
'''
    process = subprocess.Popen([sys.executable, '-c', code, str(root), str(marker)],
                               cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists()
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=5)
        assert process.returncode == 130, (stdout, stderr)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    batch = read(root / 'runs/fixture/batch.json')
    assert batch['status'] == 'interrupted' and len(batch['runs']) == 1
    native = Path(next(iter(batch['runs'].values())))
    assert read(native / 'manifest.json')['termination'] == 'interrupted'
    assert not (root / 'runs/unstarted').exists()
    from scripts import medframeqa as experiment
    monkeypatch.setattr(experiment.Model, 'from_config', lambda *a, **kw: FakeModel())
    with pytest.raises(ValueError, match='interrupted request'):
        run_model(root, 'fixture', tmp_path / 'unused.json')
