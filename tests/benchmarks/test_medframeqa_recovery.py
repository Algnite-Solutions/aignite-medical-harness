import json
from pathlib import Path

import pytest

from ama.model import ModelError
from scripts import medframeqa as onboarding
from scripts import medframeqa_recovery as recovery
from tests.support.dataset_contracts import medframeqa
from tests.support.fakes import FakeModel

ANSWER = json.dumps({'answer':'A','citations':['frame_1','frame_2'],'reasoning_summary':'Synthetic colors.'})


@pytest.mark.parametrize('exhaust', [False, True])
def test_transport_recovery_freezes_answers_and_preserves_all_attempts(tmp_path, monkeypatch, exhaust):
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'experiment'
    onboarding.prepare(source, root, count=3)
    failures = 6 if exhaust else 2
    fake = FakeModel(ANSWER, *[ModelError('model connection failed: TimeoutError', retryable=True) for _ in range(failures)],
                     *([ANSWER] if exhaust else [ANSWER, ANSWER]))
    monkeypatch.setattr(onboarding.Model, 'from_config', lambda *a, **kw: fake)
    monkeypatch.setattr(onboarding.time, 'sleep', lambda _: None)
    config = tmp_path / 'unused.json'
    result = onboarding.run_model(root, 'test-model', config)
    assert result['status'] == 'blocked'
    before = onboarding.read(root / 'runs/test-model/batch.json')
    first_id = before['episode_ids'][0]
    first_run = before['runs'][first_id]
    result = recovery.finish_model(root, 'test-model', config)
    assert result['status'] == 'completed'
    after = onboarding.read(root / 'runs/test-model/batch.json')
    assert after['runs'][first_id] == first_run
    second_id = after['episode_ids'][1]
    assert len(after['transport_attempts'][second_id]) == (6 if exhaust else 3)
    assert len(fake.requests) == (8 if exhaust else 5)
    assert result['metrics']['answer_accuracy']['num'] == (2 if exhaust else 3)
    assert result['metrics']['answer_accuracy']['den'] == 3
    assert not (root / 'runs/test-model/runtime/targets.jsonl').exists()
    # Re-entering a completed cohort issues no calls and changes no selected answers.
    recovery.finish_model(root, 'test-model', config)
    assert len(fake.requests) == (8 if exhaust else 5)


def test_authentication_error_does_not_spend_entire_cohort(tmp_path, monkeypatch):
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'experiment'
    onboarding.prepare(source, root, count=2)
    fake = FakeModel(ModelError('model endpoint returned HTTP 401', http_status=401))
    monkeypatch.setattr(onboarding.Model, 'from_config', lambda *a, **kw: fake)
    monkeypatch.setattr(onboarding.time, 'sleep', lambda _: None)
    config = tmp_path / 'unused.json'
    onboarding.run_model(root, 'test-model', config)
    result = recovery.finish_model(root, 'test-model', config)
    assert result['status'] == 'blocked_nonretryable_api_error'
    assert len(fake.requests) == 1


def test_interrupted_recovery_preserves_attempt_without_replaying(tmp_path, monkeypatch):
    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'interrupt-recovery'
    onboarding.prepare(source, root, count=2)
    fake = FakeModel(ModelError('model connection failed: TimeoutError', retryable=True), KeyboardInterrupt())
    monkeypatch.setattr(onboarding.Model, 'from_config', lambda *a, **kw: fake)
    monkeypatch.setattr(onboarding.time, 'sleep', lambda _: None)
    config = tmp_path / 'unused.json'
    assert onboarding.run_model(root, 'test-model', config)['status'] == 'blocked'
    with pytest.raises(KeyboardInterrupt):
        recovery.finish_model(root, 'test-model', config)
    batch = onboarding.read(root / 'runs/test-model/batch.json')
    assert batch['status'] == 'interrupted' and len(batch['runs']) == 1
    assert len(next(iter(batch['transport_attempts'].values()))) == 2
    with pytest.raises(ValueError, match='interrupted request'):
        recovery.finish_model(root, 'test-model', config)
    assert len(fake.requests) == 2


@pytest.mark.parametrize('tier', ['default', 'flex'])
@pytest.mark.parametrize('failure', ['timeout', 'incomplete', 'quota'])
def test_responses_native_recovery_and_resume(tmp_path, monkeypatch, tier, failure):
    import io
    import urllib.error

    source, _, _ = medframeqa(tmp_path, monkeypatch)
    root = tmp_path / 'responses'
    onboarding.prepare(source, root, count=2)
    config = tmp_path / 'models.json'
    config.write_text(json.dumps({'models': {'sol': {
        'api': 'responses', 'base_url': 'https://unused.invalid/v1',
        'model': 'test-sol', 'api_key_env': 'RESPONSES_FIXTURE_KEY',
        'service_tier': tier, 'reasoning_effort': 'medium',
        'max_output_tokens': 1024, 'temperature': 1,
    }}}))
    monkeypatch.setenv('RESPONSES_FIXTURE_KEY', 'fixture')
    monkeypatch.setattr(onboarding.time, 'sleep', lambda _: None)
    payloads = []

    def urlopen(request, timeout):
        payloads.append(json.loads(request.data))
        assert request.full_url.endswith('/responses')
        if len(payloads) == 1:
            if failure == 'timeout':
                raise TimeoutError('synthetic timeout')
            if failure == 'quota':
                raise urllib.error.HTTPError(request.full_url, 429, 'quota', {},
                    io.BytesIO(b'{"error":{"code":"insufficient_quota"}}'))
            return io.BytesIO(json.dumps({'id': 'partial', 'status': 'incomplete', 'output': [],
                'incomplete_details': {'reason': 'max_output_tokens'}}).encode())
        return io.BytesIO(json.dumps({'id': 'complete', 'status': 'completed', 'output': [
            {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': ANSWER}]}]}).encode())

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    assert onboarding.run_model(root, 'sol', config)['status'] == 'blocked'
    result = recovery.finish_model(root, 'sol', config)
    if failure == 'quota':
        assert result['status'] == 'blocked_nonretryable_api_error'
        assert len(payloads) == 1
    else:
        assert result['status'] == 'completed'
        assert result['metrics']['answer_accuracy']['den'] == 2
        assert result['metrics']['answer_accuracy']['num'] == (2 if failure == 'timeout' else 1)
        assert len(payloads) == (3 if failure == 'timeout' else 2)
        recovery.finish_model(root, 'sol', config)
        assert len(payloads) == (3 if failure == 'timeout' else 2)
    assert all(payload['store'] is False and payload['service_tier'] == tier for payload in payloads)
