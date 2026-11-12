"""Synthetic host setup checks; no administrator access or real clinical data."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import pytest

from tests.support import REPO


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts' / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def staging(module, folder, runtime):
    operator = json.loads((REPO / 'deploy/examples/ci-operator-dgx.json').read_text())
    old_runtime = '/home/aignitelab/ama-ci-runtime'
    operator = json.loads(json.dumps(operator).replace(old_runtime, str(runtime)))
    records = {'ci.json': operator, 'site.json': {},
               'execution.json': {'model_config_file': '/etc/ama/ci/models.json'},
               'candidate.json': {'token_env': 'AMA_STEP5_REAL_CDM_TOKEN'}, 'models.json': {},
               'runner-env.json': {key: 'synthetic-only' for key in module.SECRET_NAMES}}
    for name, data in records.items():
        (folder / name).write_text(json.dumps(data))
    return operator


def test_dgx_staging_validates_local_paths_and_credential_names(tmp_path, monkeypatch):
    module = load_script('install_dgx_ci_config.py')
    runtime = tmp_path / 'runtime'
    monkeypatch.setattr(module, 'RUNTIME', runtime)
    operator = staging(module, tmp_path, runtime)
    env, key = module.validate(tmp_path)
    assert key == 'AMA_STEP5_REAL_CDM_TOKEN' and set(env) == module.SECRET_NAMES
    operator['tools']['transport'] = 'ssh'
    (tmp_path / 'ci.json').write_text(json.dumps(operator))
    with pytest.raises(ValueError, match='local DGX'):
        module.validate(tmp_path)
    staging(module, tmp_path, runtime)
    (tmp_path / 'runner-env.json').write_text('{"GITHUB_TOKEN":"synthetic"}')
    with pytest.raises(ValueError, match='credentials'):
        module.validate(tmp_path)


def test_dgx_staging_rejects_nas_runtime_and_symlinks(tmp_path, monkeypatch):
    module = load_script('install_dgx_ci_config.py')
    runtime = tmp_path / 'runtime'
    monkeypatch.setattr(module, 'RUNTIME', runtime)
    operator = staging(module, tmp_path, runtime)
    operator['nas_root'] = str(tmp_path)
    (tmp_path / 'ci.json').write_text(json.dumps(operator))
    with pytest.raises(ValueError, match='separate from NAS'):
        module.validate(tmp_path)
    staging(module, tmp_path, runtime)
    (tmp_path / 'models.json').unlink()
    (tmp_path / 'models.json').symlink_to(tmp_path / 'site.json')
    with pytest.raises(ValueError, match='symlink'):
        module.validate(tmp_path)


def test_systemd_uses_rootless_user_and_dgx_local_runtime():
    module = load_script('install_dgx_ci_config.py')
    unit = module.service(1001)
    assert 'User=aignitelab' in unit
    assert 'DOCKER_HOST=unix:///run/user/1001/docker.sock' in unit
    assert '/etc/ama/ci/start_dgx_ci.py' in unit and 'StandardOutput=journal' in unit
    assert 'UMask=0077' in unit and '/Users/' not in unit


def listener(tmp_path, monkeypatch):
    module = load_script('start_dgx_ci.py')
    runtime = tmp_path / 'runtime'
    secret = runtime / 'secrets/runner-env.json'
    secret.parent.mkdir(parents=True)
    secret.write_text(json.dumps({'DGX_API_KEY': 'synthetic-model', 'AMA_STEP5_REAL_CDM_TOKEN': 'synthetic-tools'}))
    secret.chmod(0o600)
    (tmp_path / 'ci.json').write_text(json.dumps({'output_root': str(runtime / 'runs'), 'nas_root': '/synthetic-nas'}))
    monkeypatch.setattr(module, 'CONFIG', tmp_path)
    monkeypatch.setattr(module, 'check_config_permissions', lambda: None)
    return module, runtime


@pytest.mark.parametrize('failure', ['nas-timeout', 'nas-unavailable', 'docker-unavailable'])
def test_listener_refuses_unready_nas_or_docker(tmp_path, monkeypatch, failure):
    module, _ = listener(tmp_path, monkeypatch)
    def run(command, **kwargs):
        assert kwargs['timeout'] == 10
        if failure == 'nas-timeout':
            raise subprocess.TimeoutExpired(command, 10)
        if command[0] == '/usr/bin/stat':
            assert command[1] == '/synthetic-nas/processed/ama-evaluation/mimic-cxr/sample/manifest.json'
            return subprocess.CompletedProcess(command, 1 if failure == 'nas-unavailable' else 0)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(module.subprocess, 'run', run)
    monkeypatch.setattr(module.os, 'execv', lambda *a: pytest.fail('listener must stay stopped'))
    with pytest.raises(SystemExit, match='Runner blocked'):
        module.main()


def test_listener_starts_with_private_credentials_only_after_preflight(tmp_path, monkeypatch):
    module, runtime = listener(tmp_path, monkeypatch)
    commands, launched = [], []
    monkeypatch.setattr(module.subprocess, 'run', lambda cmd, **kw: commands.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setattr(module.os, 'chdir', lambda path: launched.append(('cwd', path)))
    monkeypatch.setattr(module.os, 'execv', lambda *a: launched.append(a))
    monkeypatch.setattr(module.os, 'umask', lambda value: launched.append(('umask', value)))
    with monkeypatch.context() as environment:
        environment.setattr(module.os, 'environ', dict(os.environ))
        module.main()
        assert module.os.environ['DGX_API_KEY'] == 'synthetic-model'
    assert len(commands) == 2 and commands[1] == ['docker', 'info']
    assert launched[-1] == ('/bin/bash', ['/bin/bash', str(runtime / 'actions-runner/run.sh')])


def test_listener_rejects_readable_credentials(tmp_path, monkeypatch):
    module, runtime = listener(tmp_path, monkeypatch)
    (runtime / 'secrets/runner-env.json').chmod(0o644)
    with pytest.raises(SystemExit, match='credential file permissions'):
        module.main()
