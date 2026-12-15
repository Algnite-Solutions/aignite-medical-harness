"""DGX listener startup checks with synthetic configuration and dependencies."""
import importlib.util
import json
import os
import subprocess

import pytest

from tests.support import REPO


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / 'scripts' / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def listener(tmp_path, monkeypatch):
    module = load_script('start_dgx_ci.py')
    runtime = tmp_path / 'runtime'
    secret = runtime / 'secrets/runner-env.json'
    secret.parent.mkdir(parents=True)
    secret.write_text(json.dumps({'DGX_API_KEY': 'synthetic-model', 'AMA_STEP5_REAL_CDM_TOKEN': 'synthetic-tools'}))
    secret.chmod(0o600)
    (tmp_path / 'ci.json').write_text(json.dumps({'output_root': str(runtime / 'runs'), 'nas_root': '/synthetic-nas'}))
    monkeypatch.setattr(module, 'CONFIG', tmp_path)
    monkeypatch.setenv('DOCKER_HOST', 'unix:///unwanted-system.sock')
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
            assert command[1] == '/synthetic-nas/processed/ama_benchmark/regression/mimic-cdm/open_qa/sample/manifest.json'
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
        assert module.os.environ['DOCKER_HOST'] == f'unix:///run/user/{os.getuid()}/docker.sock'
    assert len(commands) == 2 and commands[1] == ['docker', 'info']
    assert launched[-1] == ('/bin/bash', ['/bin/bash', str(runtime / 'actions-runner/run.sh')])


def test_listener_rejects_readable_credentials(tmp_path, monkeypatch):
    module, runtime = listener(tmp_path, monkeypatch)
    (runtime / 'secrets/runner-env.json').chmod(0o644)
    with pytest.raises(SystemExit, match='credential file permissions'):
        module.main()
