import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ama.model import ModelError
from ama.retrieval_experiment import prepare, request_budget, summarize
from tests.support.fakes import FakeModel
from tests.support.data import write_dataset


def test_request_budget_is_reserved_before_each_attempt_and_never_exceeded():
    state = {'model_requests': 0}
    saved = []
    budgeted = request_budget(FakeModel, state, lambda: saved.append(state['model_requests']), 2)
    client = budgeted('one', ModelError('upstream failure'), 'never sent')
    client.complete([])
    with pytest.raises(ModelError, match='upstream'):
        client.complete([])
    with pytest.raises(ModelError, match='budget reached'):
        client.complete([])
    assert len(client.requests) == 2 and saved == [1, 2] and state['model_requests'] == 2


def prepared_args(tmp_path):
    root = tmp_path / 'dataset'; root.mkdir()
    content = b'synthetic-image'; (root / 'image.jpg').write_bytes(content)
    write_dataset(root, [{'id': 'ep', 'turns': [{'id': 't1', 'evidence': [
        {'id': 'image-synthetic', 'type': 'image', 'file': 'image.jpg'}]}]}])
    cohort = tmp_path / 'cohort.json'
    cohort.write_text(json.dumps({'cases': [{'episode_id': 'ep', 'image_id': 'image-synthetic',
                                            'image_sha256': hashlib.sha256(content).hexdigest()}]}))
    config = tmp_path / 'models.json'
    config.write_text(json.dumps({'models': {'synthetic': {'base_url': 'https://example.test/v1',
                                 'model': 'synthetic', 'api_key_env': 'MISSING_SYNTHETIC_KEY'}}}))
    fixed = tmp_path / 'retrieval.json'; fixed.write_text('{"top_k":3}')
    return SimpleNamespace(config=config, model='synthetic', expected_base_url='https://example.test/v1',
                           cohort=cohort, dataset_dir=root, retrieval_config=fixed, max_tokens=100,
                           output=tmp_path / 'private', max_requests=18, max_calls=2, decision_retries=1, timeout=60)


def test_prepare_is_offline_hash_checked_and_refuses_destination_changes(tmp_path, monkeypatch):
    args = prepared_args(tmp_path)
    original = Path.open
    def guarded(path, *a, **kw):
        assert path.name not in {'targets.jsonl', 'eval.json', 'provenance.jsonl'}
        return original(path, *a, **kw)
    monkeypatch.setattr(Path, 'open', guarded)
    plan = prepare(args)
    assert plan['cases'][0]['case'] == 'case-1'
    assert plan['conditions'] == ['off', 'tool', 'prefetch']
    args.expected_base_url = 'https://other.test/v1'
    with pytest.raises(ValueError, match='endpoint differs'):
        prepare(args)


def test_prepare_refuses_changed_clinical_inputs(tmp_path):
    args = prepared_args(tmp_path)
    (args.dataset_dir / 'image.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError, match='bytes differ'):
        prepare(args)


def test_summary_keeps_first_pass_and_corrected_compliance_separate():
    row = dict(mode='tool', model_calls=2, successful_queries=1, first_pass_strict=False,
               final_strict=True, valid_decision=True, seconds=2, score=0.2)
    result = summarize({'phase': 'complete', 'model_requests': 2, 'tasks': [row]})
    assert result['conditions'][0]['first_pass_strict'] == 0
    assert result['conditions'][0]['final_strict'] == 1
    assert result['clinical_effect_established'] is False
