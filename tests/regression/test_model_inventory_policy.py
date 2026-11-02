import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from ama.regression.execution import fetch_model_inventory
from ama.regression.config import RegressionError
from ama.regression.inputs import digest


def policy(tmp_path, enabled=True, model=None):
    model = model or {'model': 'test-model', 'base_url': 'https://test.invalid/v1'}
    evidence = tmp_path/'evidence.json'
    evidence.write_text(json.dumps({'synthetic_only': True, 'model_configs': {'test': model},
        'results': [{'alias': 'test', 'answer_matches': True, 'calls': [{'error': None}]}]}))
    return SimpleNamespace(model='test', model_inventory_policy=(
        'allow_unsupported_with_capability_evidence' if enabled else 'required'),
        model_inventory_capability_evidence=str(evidence),
        model_inventory_capability_evidence_sha256=digest(evidence)), model


@pytest.mark.parametrize('status', [404, 405])
def test_explicit_unsupported_inventory_records_status_and_bound_evidence(tmp_path, monkeypatch, status):
    config, model = policy(tmp_path)
    def fail(*a, **kw):
        raise HTTPError('https://test.invalid/v1/models', status, 'unsupported', {}, io.BytesIO())
    monkeypatch.setattr('ama.regression.execution.urllib.request.urlopen', fail)
    result = fetch_model_inventory(None, config=config, model=model, runtime_base=tmp_path)
    assert result['http_status'] == status
    assert result['identity_status'] == 'alias_only_unverified'
    assert result['capability_evidence_sha256'] == config.model_inventory_capability_evidence_sha256


@pytest.mark.parametrize('status,enabled', [(404, False), (405, False), (401, True),
    (403, True), (429, True), (500, True)])
def test_required_listing_and_other_http_failures_still_fail(tmp_path, monkeypatch, status, enabled):
    config, model = policy(tmp_path, enabled)
    def fail(*a, **kw):
        raise HTTPError('https://test.invalid/v1/models', status, 'failure', {}, io.BytesIO())
    monkeypatch.setattr('ama.regression.execution.urllib.request.urlopen', fail)
    with pytest.raises(HTTPError) as exc:
        fetch_model_inventory(None, config=config, model=model, runtime_base=tmp_path)
    assert exc.value.code == status


def test_known_listing_missing_requested_model_still_fails(tmp_path, monkeypatch):
    config, model = policy(tmp_path)
    monkeypatch.setattr('ama.regression.execution.urllib.request.urlopen',
        lambda *a, **kw: io.BytesIO(json.dumps({'data': [{'id': 'other-model'}]}).encode()))
    with pytest.raises(RegressionError, match='requested_model_unavailable'):
        fetch_model_inventory(None, config=config, model=model, runtime_base=tmp_path)


@pytest.mark.parametrize('changed', ['config', 'evidence'])
def test_capability_evidence_must_match_model_and_frozen_bytes(tmp_path, monkeypatch, changed):
    config, model = policy(tmp_path)
    def fail(*a, **kw):
        raise HTTPError('https://test.invalid/v1/models', 404, 'unsupported', {}, io.BytesIO())
    monkeypatch.setattr('ama.regression.execution.urllib.request.urlopen', fail)
    if changed == 'config':
        model = {**model, 'max_tokens': 8096}
    else:
        (tmp_path/'evidence.json').write_text('{}')
    with pytest.raises(RegressionError):
        fetch_model_inventory(None, config=config, model=model, runtime_base=tmp_path)
