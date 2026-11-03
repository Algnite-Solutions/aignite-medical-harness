from tests.support import REPO
"""Configuration resolution is shared by preflight and the standard execution path."""
import copy
import io
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from ama.regression.config import Site, RegressionError
from ama.regression.inference import resolve_inference, inference_identity


BASE = {'base_url': 'http://unused.invalid/v1', 'model': 'qwen3.6',
        'api_key_env': 'FIXTURE_KEY', 'temperature': 1, 'max_tokens': 2048,
        'top_p': .95, 'chat_template_kwargs': {'enable_thinking': False, 'other': 'kept'}}


def site(**kwargs):
    return Site.model_validate({'schema': 'ama-regression-site-v1',
        'benchmarks': {'pathvqa': {'enabled': True}, 'mimic-cxr': {'enabled': True}}, **kwargs})


def test_defaults_overrides_and_base_alias_unchanged():
    original = copy.deepcopy(BASE)
    config = site(benchmarks={
        'pathvqa': {'enabled': True, 'inference': {'max_tokens': 4096}},
        'mimic-cxr': {'enabled': True}})
    path = resolve_inference(config, 'pathvqa', BASE, thinking_adapter='qwen_chat_template')
    cxr = resolve_inference(config, 'mimic-cxr', BASE, thinking_adapter='qwen_chat_template')
    assert path['max_tokens'] == 4096 and cxr['max_tokens'] == 8192
    assert path['temperature'] == cxr['temperature'] == 0
    assert path['top_p'] == .95
    assert path['chat_template_kwargs'] == {'enable_thinking': True, 'other': 'kept'}
    assert BASE == original


@pytest.mark.parametrize('values', [{'max_tokens': 0}, {'max_tokens': True},
    {'temperature': -1}, {'temperature': float('nan')}, {'thinking': 'true'}, {'max_tokens': None}])
def test_invalid_defaults_rejected(values):
    with pytest.raises(ValidationError):
        site(inference=values)


def test_only_v1_and_explicit_supported_mapping():
    config = Site.model_validate({'schema': 'ama-regression-site-v1',
        'benchmarks': {'pathvqa': {'enabled': True}}})
    assert resolve_inference(config, 'pathvqa', BASE, thinking_adapter='qwen_chat_template')['max_tokens'] == 8192
    with pytest.raises(ValidationError):
        Site.model_validate({**config.model_dump(by_alias=True), 'schema': 'ama-regression-site-v2'})
    for adapter, model in [(None, BASE), ('qwen_chat_template', {**BASE, 'model': 'other'})]:
        with pytest.raises(RegressionError, match='thinking_mapping_unsupported'):
            resolve_inference(site(), 'pathvqa', model, thinking_adapter=adapter)


def test_override_false_is_not_lost_and_null_rejected():
    config = site(benchmarks={'pathvqa': {'enabled': True, 'inference': {'thinking': False}}})
    assert resolve_inference(config, 'pathvqa', BASE, thinking_adapter='qwen_chat_template')['chat_template_kwargs']['enable_thinking'] is False
    with pytest.raises(ValidationError):
        site(benchmarks={'pathvqa': {'enabled': True, 'inference': {'thinking': None}}})


def test_discovery_sage_mapping_is_explicit_and_endpoint_scoped():
    base = {**BASE, 'model': 'Sage-A1.5',
            'base_url': 'https://discovery-api.intern-ai.org.cn/v1'}
    resolved = resolve_inference(site(), 'pathvqa', base,
                                 thinking_adapter='discovery_sage_chat_template')
    assert resolved['chat_template_kwargs'] == {'enable_thinking': True, 'other': 'kept'}
    assert resolved['max_tokens'] == 8192 and resolved['temperature'] == 0
    for bad in [{**base, 'model': 'Sage-other'}, {**base, 'base_url': 'https://other.invalid/v1'}]:
        with pytest.raises(RegressionError, match='thinking_mapping_unsupported'):
            resolve_inference(site(), 'pathvqa', bad, thinking_adapter='discovery_sage_chat_template')


def test_check_and_execution_use_identical_private_request_config(bundle, tmp_path, monkeypatch):
    from ama.regression import execution as e
    from ama.regression.cli import check
    from ama.regression.inputs import digest
    from tests.support.deployment import make_release
    _, _, config = bundle
    config['schema'] = 'ama-regression-site-v1'
    # Model settings come from the shared execution configuration.
    config['benchmarks']['rocov2']['sample']['model'] = None
    config['benchmarks']['rocov2']['sample']['budget'] = None
    config['benchmarks']['rocov2']['inference'] = {'max_tokens': 4096}
    model_path = tmp_path / 'model.json'
    model_path.write_text(json.dumps({'models': {'fixture': BASE}}))
    release = make_release(tmp_path / 'release')
    runtime = {'schema': 'ama-regression-execution-v1', 'model': 'fixture',
        'model_config_file': str(model_path), 'thinking_adapter': 'qwen_chat_template',
        'model_capabilities': {'vision': True, 'tools': True},
        'release_manifest': str(release), 'release_sha256': digest(release), 'platform': 'linux/arm64',
        'source_directory': str(REPO / 'src'),
        'budgets': {'sample': {'rocov2': {'max_calls_per_turn': 1, 'request_timeout_seconds': 300.,
                                        'max_run_seconds': 9000.}}}}
    execution_file = tmp_path / 'execution.json'; execution_file.write_text(json.dumps(runtime))
    site_file = tmp_path / 'site.json'; site_file.write_text(json.dumps(config))
    parsed = Site.model_validate(config)
    expected = resolve_inference(parsed, 'rocov2', BASE, thinking_adapter='qwen_chat_template')
    preflight = check(parsed, names=['rocov2'], execution_file=execution_file)['benchmarks'][0]
    assert preflight['status'] == 'ready'
    assert preflight['inference'] == inference_identity(expected)
    assert check(parsed, names=['rocov2'])['benchmarks'][0]['category'] == 'execution_config_required'
    monkeypatch.setenv('FIXTURE_KEY', 'fixture')
    monkeypatch.setattr(e, 'inspect_image', lambda *a: {})
    monkeypatch.setattr(e.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'{"data":[{"id":"qwen3.6"}]}'))
    captured = []
    def inspect_mount(command, *args, **kwargs):
        for i, value in enumerate(command):
            if value == '--mount' and 'target=/config/ama.json,' in command[i + 1]:
                path = command[i + 1].split('source=', 1)[1].split(',', 1)[0]
                captured.append(json.loads(Path(path).read_text())['models']['fixture'])
        raise KeyboardInterrupt()  # No inference needed to verify the real command boundary.
    monkeypatch.setattr(e, 'run_container', inspect_mount)
    result = e.execute_suite(site_file, execution_file, tmp_path / 'report')
    assert captured == [expected]
    row = result['benchmarks'][0]
    assert row['inference'] == preflight['inference']
    assert row['identity']['model_config_sha256'] == preflight['inference']['config_sha256']
    assert json.loads(model_path.read_text())['models']['fixture'] == BASE


def test_resolution_reaches_wire_without_global_model_change(monkeypatch):
    from ama.model import Model
    monkeypatch.setenv('FIXTURE_KEY', 'fixture')
    payloads = []
    def respond(request, timeout):
        payloads.append(json.loads(request.data))
        return io.BytesIO(b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}')
    monkeypatch.setattr('urllib.request.urlopen', respond)
    Model('base', BASE).complete([{'role': 'user', 'content': 'synthetic'}])
    effective = resolve_inference(site(), 'pathvqa', BASE, thinking_adapter='qwen_chat_template')
    Model('resolved', effective).complete([{'role': 'user', 'content': 'synthetic'}])
    assert payloads[0]['max_tokens'] == 2048 and payloads[0]['chat_template_kwargs']['enable_thinking'] is False
    assert payloads[1]['max_tokens'] == 8192 and payloads[1]['chat_template_kwargs']['enable_thinking'] is True


def test_disabled_tasks_do_not_require_model_or_data_access(tmp_path):
    from ama.regression.cli import check
    config = site(benchmarks={'pathvqa': {'enabled': False}})
    result = check(config, names=['pathvqa'], execution_file=tmp_path / 'does-not-exist.json')
    assert result['benchmarks'] == [{'benchmark': 'pathvqa', 'status': 'disabled'}]
