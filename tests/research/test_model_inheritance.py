import json

import pytest

from ama.runner import execute
from tests.research.test_research import Parent, SyntheticRuntime, child_model, config, dataset


@pytest.mark.parametrize('alias,provider_model', [
    ('discovery-sage-a1.5', 'Sage-A1.5'),
    ('discovery-deepseek-v4.1-flash-1017', 'deepseek-v4.1-flash-1017'),
    ('deepseek-v4-flash', 'Deepseek-v4'),
    ('sol', 'gpt-6.1-sol'),
])
def test_child_inherits_actual_parent_config_despite_stale_research_alias(tmp_path, monkeypatch, alias, provider_model):
    import ama.research.session as module
    parent = Parent()
    parent.name = alias
    parent.config = {'model': provider_model, 'base_url': 'https://synthetic.invalid',
                     'api_key_env': 'SYNTHETIC_KEY', 'service_tier': 'default'}
    requested = []
    def factory(name, path, timeout):
        requested.append((name, json.loads(path.read_text())['models'][name]))
        return child_model()
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', factory)
    options = config()  # deliberately contains an unrelated old child alias
    run = execute(dataset(tmp_path/'data'), parent, research_config=options, runs_root=tmp_path/'runs')
    assert requested and all(name == alias and settings == parent.config for name, settings in requested)
    assert options.model == 'child'  # caller/frozen configuration was not mutated
    manifest = json.loads((run/'manifest.json').read_text())
    assert manifest['research']['config']['model'] == alias
    assert manifest['research']['accounting']['sealed'] >= 1


def test_explicit_child_override_is_opt_in(tmp_path, monkeypatch):
    import ama.research.session as module
    requested = []
    def factory(name, path, timeout):
        requested.append(name)
        return child_model()
    monkeypatch.setattr(module, 'DockerRuntime', SyntheticRuntime)
    monkeypatch.setattr(module.Model, 'from_config', factory)
    execute(dataset(tmp_path/'data'), Parent(), research_config=config(inherit_parent_model=False),
            runs_root=tmp_path/'runs')
    assert requested and set(requested) == {'child'}
