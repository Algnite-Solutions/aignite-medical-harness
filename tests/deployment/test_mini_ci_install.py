from tests.support import REPO
"""Installation material checks never require administrator access or a live NAS."""
import importlib.util
import json
from pathlib import Path

import pytest


def script(name):
    path = REPO / 'scripts' / name
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage(module, directory):
    for name in module.FILES:
        (directory / name).write_text('{}' if name.endswith('.json') else 'test')
    (directory / 'ci.json').write_text(json.dumps({'output_root': str(module.RUNTIME / 'runs'), 'site_config': str(module.DEST / 'site.json')}))
    (directory / 'runner-env.json').write_text(json.dumps({key: 'synthetic-only' for key in module.SECRET_NAMES}))


def test_staging_accepts_only_expected_secret_names(tmp_path):
    module = script('install_mini_ci_config.py')
    stage(module, tmp_path)
    module.validate(tmp_path)
    (tmp_path / 'runner-env.json').write_text('{"AMA_STEP5_REAL_CDM_TOKEN":"synthetic"}')
    module.validate(tmp_path)
    (tmp_path / 'runner-env.json').write_text('{"DGX_API_KEY":"synthetic"}')
    with pytest.raises(ValueError):
        module.validate(tmp_path)
    (tmp_path / 'runner-env.json').write_text('{"GITHUB_TOKEN":"synthetic"}')
    with pytest.raises(ValueError, match='exactly'):
        module.validate(tmp_path)


def test_staging_rejects_symlink_and_wrong_runtime(tmp_path):
    module = script('install_mini_ci_config.py')
    stage(module, tmp_path)
    (tmp_path / 'ci.json').write_text('{"output_root":"/tmp/other","site_config":"/tmp/site.json"}')
    with pytest.raises(ValueError, match='operator paths'):
        module.validate(tmp_path)
    (tmp_path / 'models.json').unlink()
    (tmp_path / 'models.json').symlink_to(tmp_path / 'site.json')
    with pytest.raises(ValueError, match='symlink'):
        module.validate(tmp_path)


def test_listener_blocks_on_nas_timeout(monkeypatch):
    module = script('start_mini_ci.py')
    monkeypatch.setattr(module, 'check_config_permissions', lambda: None)
    def timeout(*args, **kwargs):
        assert kwargs['timeout'] == 10
        raise module.subprocess.TimeoutExpired(args[0], 10)
    monkeypatch.setattr(module.subprocess, 'run', timeout)
    monkeypatch.setattr(module.os, 'execv', lambda *a: pytest.fail('Must not start listener'))
    with pytest.raises(SystemExit, match='NAS stat timeout'):
        module.main()


def test_listener_rejects_missing_configuration(tmp_path, monkeypatch):
    module = script('start_mini_ci.py')
    monkeypatch.setattr(module, 'CONFIG', tmp_path)
    with pytest.raises(SystemExit, match='configuration permissions'):
        module.check_config_permissions()


def test_listener_rejects_readable_credentials(tmp_path, monkeypatch):
    module = script('start_mini_ci.py')
    monkeypatch.setattr(module, 'RUNTIME', tmp_path)
    monkeypatch.setattr(module, 'check_config_permissions', lambda: None)
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **k: module.subprocess.CompletedProcess([], 0))
    secret = tmp_path / 'secrets/runner-env.json'
    secret.parent.mkdir()
    secret.write_text('{}')
    secret.chmod(0o644)
    with pytest.raises(SystemExit, match='credential file permissions'):
        module.main()
