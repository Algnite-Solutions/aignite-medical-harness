"""Deployment boundaries: immutable inputs, owned candidates and honest failure state."""
from tests.support.deployment import BASE, make_release, image_inspection, fake_docker, make_git_export, fake_builder
import json
import os
from pathlib import Path
import subprocess

import pytest
from pydantic import ValidationError

from ama import deployment as d
from ama import container_images as ci
from ama.remote_tools.data import initialize
from ama.remote_tools.protocol import RemoteError
from tests.support.initialization import prepared




@pytest.mark.parametrize('update', [{'tools_image': 'localhost:15000/ama-tools:latest'},
    {'candidate': 'shared'}, {'host_port': 8000}, {'bind_host': 'user@host'},
    {'data_directory': 'relative'}, {'session_mb': 512}, {'token_env': 'TOKEN=value'},
    {'code_sha': 'branch-name'}, {'platform': 'linux/x86_64'}])
def test_candidate_requires_explicit_immutable_isolated_configuration(candidate, update):
    config, _ = candidate
    with pytest.raises(ValidationError):
        d.CandidateConfig.model_validate({**config.model_dump(by_alias=True), **update})


def test_plan_is_offline_and_mounts_only_registered_files(candidate, monkeypatch):
    config, state = candidate
    monkeypatch.setattr(d, '_run', lambda *a, **k: pytest.fail('plan must not call Docker/network'))
    compose, server, client = d.plan(config, state)
    assert not state.exists()
    service = compose['services']['tools']
    assert compose['name'] == 'ama-candidate-test'
    assert service['read_only'] and service['user'] == '10001:10001'
    assert service['cap_drop'] == ['ALL'] and service['pull_policy'] == 'never'
    assert all(v['read_only'] and not v['bind']['create_host_path'] for v in service['volumes'])
    assert {v['target'] for v in service['volumes']} == {
        '/data/data.sqlite3', '/data/registration.json', '/etc/ama/server.json', '/etc/ama/readiness.json'}
    assert all(not Path(v['source']).is_dir() for v in service['volumes'])
    assert client.environment_id == config.candidate and server.work_directory == '/work/sessions'
    assert 'TEST_CANDIDATE_TOKEN' in service['environment']['AMA_TOOLS_TOKEN']
    assert 'targets' not in json.dumps(compose)


def test_plan_rejects_state_data_overlap_and_symlinks(candidate, tmp_path):
    config, _ = candidate
    with pytest.raises(RemoteError, match='state_data_overlap'):
        d.plan(config, Path(config.data_directory) / 'candidate')
    linked = tmp_path / 'linked'; linked.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        d.plan(config, linked / 'state')










@pytest.mark.parametrize('change', [{'Id': 'sha256:' + '0' * 64}, {'Architecture': 'amd64'},
    {'Config': {'Labels': {'org.opencontainers.image.revision': 'a' * 40}}}])
def test_import_inspects_actual_image_id_platform_and_provenance(candidate, monkeypatch, change):
    config, _ = candidate
    monkeypatch.setattr(ci, '_run', lambda *a, **k: image_inspection(config, 'tools', **change))
    release = ci.read_release(config.release_manifest, config.release_sha256)
    with pytest.raises(RemoteError, match='image_identity_mismatch'):
        ci.inspect_image(next(item for item in release.images if item.role == 'tools'), release)


def test_deployment_requires_auth_before_docker_or_state_mutation(candidate, monkeypatch):
    config, state = candidate
    monkeypatch.delenv(config.token_env, raising=False)
    monkeypatch.setattr(d, '_run', lambda *a, **k: pytest.fail('token checked first'))
    with pytest.raises(RemoteError, match='token_missing'):
        d.deploy(config, state)
    assert not state.exists()


def test_failed_readiness_is_persisted_and_never_claims_ready(candidate, monkeypatch):
    config, state = candidate
    monkeypatch.setenv(config.token_env, 'DO-NOT-WRITE-ME')
    monkeypatch.setattr(d, '_run', fake_docker(config))
    def fail(*a, **k):
        raise RemoteError('candidate_not_ready')
    monkeypatch.setattr(d, '_ready', fail)
    with pytest.raises(RemoteError):
        d.deploy(config, state)
    manifest = json.loads((state / 'manifest.json').read_text())
    assert manifest['status'] == 'failed' and manifest['acceptance'] == 'not_run'
    assert all('DO-NOT-WRITE-ME' not in p.read_text() for p in state.iterdir())
    assert (state.stat().st_mode & 0o777) == 0o700
    # Explicit stop remains usable after failure, without source data or token.
    monkeypatch.delenv(config.token_env)
    assert d.stop(config, state)['status'] == 'stopped'


def test_existing_project_is_never_replaced(candidate, monkeypatch):
    config, state = candidate
    monkeypatch.setenv(config.token_env, 'secret')
    monkeypatch.setattr(d, '_run', lambda *a, **k: b'existing-container\n')
    with pytest.raises(RemoteError, match='candidate_project_exists'):
        d.deploy(config, state)
    assert not state.exists()


@pytest.mark.parametrize('file', ['compose.json', 'server.json', 'readiness.json'])
def test_owned_state_rejects_generated_configuration_drift(candidate, monkeypatch, file):
    config, state = candidate
    monkeypatch.setenv(config.token_env, 'secret')
    monkeypatch.setattr(d, '_run', fake_docker(config))
    monkeypatch.setattr(d, '_ready', lambda *a, **k: None)
    assert d.deploy(config, state)['status'] == 'ready'
    path = state / file; path.chmod(0o600); path.write_text('{}')
    monkeypatch.setattr(d, '_run', lambda *a, **k: pytest.fail('drift must block before Docker'))
    with pytest.raises(RemoteError, match='candidate_config_changed'):
        d.stop(config, state)




@pytest.mark.parametrize('umask', [0o022, 0o077])
def test_build_context_uses_committed_allowlist_not_working_data_or_secrets(tmp_path, umask):
    repo, sha = make_git_export(tmp_path)
    output = tmp_path / 'context'
    old_umask = os.umask(umask)
    try:
        result = d.export_context(repo, sha, output)
    finally:
        os.umask(old_umask)
    assert result['status'] == 'exported'
    assert output.stat().st_mode & 0o777 == 0o700
    assert (output / 'src').stat().st_mode & 0o777 == 0o755
    assert (output / 'src/ama').stat().st_mode & 0o777 == 0o755
    assert (output / 'src/ama/__init__.py').stat().st_mode & 0o777 == 0o444
    assert (output / 'src/ama/__init__.py').read_bytes() == b'original'
    assert (output / 'src/ama/evaluation/grading_prompts.yaml').read_bytes() == b'diagnosis: example'
    assert not (output / 'src/ama/evaluation/private.yaml').exists()
    assert not (output / '.git').exists() and not (output / '.env').exists()
    assert not (output / 'local_data').exists() and not (output / 'src/ama/credentials.json').exists()
    manifest = json.loads((output / 'context-manifest.json').read_text())
    assert manifest['code_sha'] == sha




def test_build_exports_both_roles_and_architectures_without_a_registry(tmp_path, monkeypatch):
    repo, sha = make_git_export(tmp_path)
    context = tmp_path / 'context'; d.export_context(repo, sha, context)
    calls = []; monkeypatch.setattr(ci, '_run', fake_builder(context, calls))
    result = ci.build_images(context, tmp_path / 'build', ['linux/arm64', 'linux/amd64'])
    assert result['images'] == 4 and result['identity_kind'] == 'docker-image-id-and-archive-sha256'
    release = ci.read_release(tmp_path / 'build/release.json', result['release_sha256'], verify_archives=True)
    assert len(release.images) == 4 and release.base_image == BASE
    assert all('--push' not in call and 'pull' not in call for call in calls)
    saves = [call for call in calls if call[:3] == ['docker', 'image', 'save']]
    assert len(saves) == 4 and all(call[-1].startswith('sha256:') for call in saves)
    (context / 'secrets.txt').write_text('secret')
    with pytest.raises(RemoteError, match='context_drift'):
        ci.build_images(context, tmp_path / 'other', ['linux/arm64'])


def test_publish_is_verified_atomic_and_cannot_overwrite_a_release(tmp_path):
    source = make_release(tmp_path / 'source')
    expected = ci.digest(source)
    root = tmp_path / 'nas-releases'; root.mkdir()
    result = ci.publish_release(source, expected, root, 'release-one')
    assert result['status'] == 'published'
    target = root / 'release-one/release.json'
    assert ci.digest(target) == expected
    assert {p.name for p in target.parent.iterdir()} == {'release.json', 'ama-tools-arm64.tar', 'ama-harness-arm64.tar'}
    with pytest.raises(RemoteError, match='release_exists'):
        ci.publish_release(source, expected, root, 'release-one')
    assert ci.digest(target) == expected
    assert not list(root.glob('.*'))


def test_corrupt_archive_or_manifest_blocks_import_before_docker(tmp_path, monkeypatch):
    source = make_release(tmp_path / 'source'); expected = ci.digest(source)
    monkeypatch.setattr(ci, '_run', lambda *a, **k: pytest.fail('must verify before docker load'))
    with pytest.raises(RemoteError, match='release_manifest_identity_mismatch'):
        ci.import_release(source, '0' * 64, 'linux/arm64')
    (source.parent / 'ama-tools-arm64.tar').write_bytes(b'changed archive')
    with pytest.raises(RemoteError, match='image_archive_identity_mismatch'):
        ci.import_release(source, expected, 'linux/arm64')


def test_import_checks_actual_loaded_image_instead_of_trusting_package_metadata(candidate, monkeypatch):
    config, _ = candidate; calls = []
    def run(command, **kwargs):
        calls.append(command)
        if command[:3] == ['docker', 'image', 'inspect']:
            return image_inspection(config, 'harness', Architecture='amd64')
        return b''
    monkeypatch.setattr(ci, '_run', run)
    with pytest.raises(RemoteError, match='image_identity_mismatch'):
        ci.import_release(config.release_manifest, config.release_sha256, config.platform)
    assert calls[0][:3] == ['docker', 'image', 'load']
    assert all('pull' not in command and 'push' not in command for command in calls)


def test_deployment_cli_does_not_load_dotenv_or_echo_private_errors(tmp_path, monkeypatch, capsys):
    from ama.cli import main
    monkeypatch.setattr('ama.cli._load_dotenv', lambda: pytest.fail('no .env'))
    config = tmp_path / 'PRIVATE.json'; config.write_text('{"token":"PRIVATE-SECRET"}')
    assert main(['deployment', 'plan', '--config', str(config), '--state-dir', str(tmp_path / 'state')]) == 2
    assert 'PRIVATE' not in capsys.readouterr().out
