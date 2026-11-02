"""Explicit candidate deployment and acceptance-gated shared tools promotion.

Build/publish on mini; import/deploy on the tools host. Docker output and private
manifests stay on their host; CLI prints only identities and aggregate state.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import time

from pydantic import Field, model_validator

from .remote_tools.cli import ServeConfig
from .remote_tools.client import ClientConfig, RemoteClient
from .remote_tools.data import RegisteredData
from .remote_tools.protocol import PROTOCOL, RemoteError, Strict
from .regression.inputs import no_symlinks
from .container_images import (SHA, _sha, _json, _run, _write, export_context,
                               build_images, publish_release, import_release, read_release, inspect_image)


class CandidateConfig(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-tools-candidate-v1$')
    candidate: str = Field(pattern=r'^candidate-[a-z0-9][a-z0-9-]{0,39}$')
    code_sha: str = Field(pattern=SHA)
    release_manifest: str
    release_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    platform: str = Field(pattern=r'^linux/(arm64|amd64)$')
    data_directory: str
    registration_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    token_env: str = Field(pattern=r'^[A-Za-z_][A-Za-z0-9_]*$')
    bind_host: str = '127.0.0.1'
    host_port: int = Field(ge=18000, le=65535)
    ttl_seconds: float = Field(default=600.0, gt=0, le=86400)
    max_sessions: int = Field(default=32, gt=0, le=1024)
    memory_mb: int = Field(default=512, ge=128, le=65536)
    session_mb: int = Field(default=128, ge=16, le=32768)
    cpus: float = Field(default=1.0, gt=0, le=128)
    pids_limit: int = Field(default=128, ge=32, le=4096)
    ready_timeout_seconds: float = Field(default=90.0, gt=0, le=600)
    stop_grace_seconds: int = Field(default=35, ge=5, le=300)
    control_directory: str | None = None

    @model_validator(mode='after')
    def addresses(self):
        ipaddress.ip_address(self.bind_host)
        if self.session_mb >= self.memory_mb:
            raise ValueError('session_memory_must_fit')
        if not Path(self.data_directory).is_absolute() or not Path(self.release_manifest).is_absolute():
            raise ValueError('absolute_data_path_required')
        if self.control_directory and not Path(self.control_directory).is_absolute():
            raise ValueError('absolute_control_path_required')
        return self


def _bind(source, target):
    return {'type': 'bind', 'source': str(source), 'target': target, 'read_only': True,
            'bind': {'create_host_path': False}}


def plan(config: CandidateConfig, state: Path):
    no_symlinks(state)
    if not state.is_absolute() or state.is_symlink():
        raise RemoteError('absolute_private_state_required')
    release = read_release(config.release_manifest, config.release_sha256, platform=config.platform)
    if release.code_sha != config.code_sha:
        raise RemoteError('release_code_mismatch')
    tools_image = next(item.image_id for item in release.images
                       if item.role == 'tools' and item.platform == config.platform)
    data = RegisteredData(config.data_directory, config.registration_sha256)
    root = Path(config.data_directory).resolve()
    if state.resolve() == root or root in state.resolve().parents or state.resolve() in root.parents:
        raise RemoteError('state_data_overlap')
    server = ServeConfig.model_validate({'schema': 'ama-tools-server-v1', 'data_directory': '/data',
        'registration_sha256': config.registration_sha256, 'code_version': config.code_sha,
        'environment_id': config.candidate, 'token_env': 'AMA_TOOLS_TOKEN', 'work_directory': '/work/sessions',
        'host': '0.0.0.0', 'port': 8080, 'ttl_seconds': config.ttl_seconds, 'max_sessions': config.max_sessions,
        'control_directory': '/control' if config.control_directory else None})
    client = ClientConfig.model_validate({'schema': 'ama-tools-client-v1', 'base_url': 'http://127.0.0.1:8080',
        'token_env': 'AMA_TOOLS_TOKEN', 'code_version': config.code_sha, 'environment_id': config.candidate,
        'data': data.identity().model_dump(), 'tool_schema_sha256': data.registration.tool_schema_sha256,
        'connect_timeout_seconds': 2.0, 'request_timeout_seconds': 5.0})
    service = {'image': tools_image, 'platform': config.platform, 'pull_policy': 'never',
        'read_only': True, 'user': '10001:10001', 'init': True, 'restart': 'unless-stopped',
        'cap_drop': ['ALL'], 'security_opt': ['no-new-privileges:true'],
        'environment': {'AMA_TOOLS_TOKEN': '${' + config.token_env + ':?required}'},
        'ports': [{'host_ip': config.bind_host, 'published': str(config.host_port), 'target': 8080,
                   'protocol': 'tcp'}],
        'volumes': [_bind(root / 'data.sqlite3', '/data/data.sqlite3'),
                    _bind(root / 'registration.json', '/data/registration.json'),
                    _bind(state / 'server.json', '/etc/ama/server.json'),
                    _bind(state / 'readiness.json', '/etc/ama/readiness.json')],
        'tmpfs': [f'/work:rw,noexec,nosuid,size={config.session_mb}m,uid=10001,gid=10001,mode=0700',
                  '/tmp:rw,noexec,nosuid,size=16m,uid=10001,gid=10001,mode=0700'],
        'mem_limit': f'{config.memory_mb}m', 'cpus': config.cpus, 'pids_limit': config.pids_limit,
        'stop_grace_period': f'{config.stop_grace_seconds}s',
        'healthcheck': {'test': ['CMD', 'ama', 'tools', 'probe', '--config', '/etc/ama/readiness.json'],
                        'interval': '10s', 'timeout': '8s', 'retries': 3, 'start_period': '5s'},
        'logging': {'driver': 'json-file', 'options': {'max-size': '10m', 'max-file': '3'}},
        'labels': {'org.ama.candidate': config.candidate, 'org.ama.code.sha': config.code_sha}}
    if config.control_directory:
        control = Path(config.control_directory)
        no_symlinks(control)
        if not control.is_dir():
            raise RemoteError('control_directory_missing')
        service['volumes'].append({**_bind(control, '/control'), 'read_only': False})
    return {'name': 'ama-' + config.candidate, 'services': {'tools': service}}, server, client


def _fingerprint(config):
    # New optional control capability must not invalidate old candidate ownership.
    return _sha(_json(config.model_dump(by_alias=True, exclude_none=True)))


def _compose(state, *arguments, env=None, timeout=120):
    return _run(['docker', 'compose', '--env-file', '/dev/null', '-f', str(state / 'compose.json'),
                 *arguments], env=env, timeout=timeout)


def _environment(config):
    token = os.environ.get(config.token_env)
    if not token:
        raise RemoteError('token_missing')
    # Disable ambient .env interpolation. Only the explicitly named token is passed.
    return {**os.environ, config.token_env: token}


def _manifest(state):
    return json.loads((state / 'manifest.json').read_text())


def candidate_identity(manifest):
    """Acceptance binds deployment identity, never a mutable health observation."""
    health_fields = {'status', 'category', 'verified_at', 'health_checked_at', 'stopped_at',
                     'readiness_scope', 'acceptance'}
    return {'schema': 'ama-candidate-identity-v1',
            'deployment': {key: value for key, value in manifest.items() if key not in health_fields}}


def candidate_identity_sha256(manifest):
    from .regression.inputs import canonical
    return canonical(candidate_identity(manifest))


def _owned(config, state):
    no_symlinks(state)
    for name in ('manifest.json', 'compose.json', 'server.json', 'readiness.json'):
        no_symlinks(state / name)
    manifest = _manifest(state)
    if (manifest.get('config_sha256') != _fingerprint(config)
            or any(manifest.get('files', {}).get(name) != _sha((state / name).read_bytes())
                   for name in ('compose.json', 'server.json', 'readiness.json'))):
        raise RemoteError('candidate_config_changed')
    return manifest


def _probe(config, client):
    host = '127.0.0.1' if config.bind_host == '0.0.0.0' else config.bind_host
    if ':' in host:
        host = '[' + ('::1' if host == '::' else host) + ']'
    outside = client.model_copy(update={'base_url': f'http://{host}:{config.host_port}',
                                       'token_env': config.token_env})
    remote = RemoteClient(outside)
    remote.info()
    try:
        remote.request('GET', '/v1/not-a-tool')
    except RemoteError as exc:
        if exc.category == 'endpoint_unknown' and exc.status == 404:
            return
    raise RemoteError('negative_probe_failed')


def _ready(config, state, client, *, wait):
    release = read_release(config.release_manifest, config.release_sha256, platform=config.platform)
    expected_image = next(item.image_id for item in release.images
                          if item.role == 'tools' and item.platform == config.platform)
    deadline = time.monotonic() + (config.ready_timeout_seconds if wait else 0)
    while True:
        try:
            ids = _compose(state, 'ps', '-q', 'tools', env=_environment(config)).decode().split()
            if len(ids) != 1:
                raise RemoteError('candidate_container_missing')
            value = json.loads(_run(['docker', 'inspect', ids[0]]))[0]
            if (value['Config']['Image'] != expected_image or value['Image'] != expected_image
                    or value['Config'].get('Labels', {}).get('com.docker.compose.project') != 'ama-' + config.candidate
                    or not value['State']['Running'] or value['State'].get('Health', {}).get('Status') != 'healthy'):
                raise RemoteError('candidate_not_healthy')
            _probe(config, client)
            return
        except RemoteError:
            if time.monotonic() >= deadline:
                raise RemoteError('candidate_not_ready') from None
            time.sleep(min(1, max(0, deadline - time.monotonic())))


def deploy(config, state):
    compose, server, client = plan(config, state)
    if state.exists():
        raise RemoteError('candidate_state_exists')
    env = _environment(config)
    # Refuse to replace any existing Compose project, including a stopped one.
    existing = _run(['docker', 'ps', '-aq', '--filter', 'label=com.docker.compose.project=ama-' + config.candidate])
    if existing.strip():
        raise RemoteError('candidate_project_exists')
    release = read_release(config.release_manifest, config.release_sha256, platform=config.platform)
    images = {item.role: inspect_image(item, release) for item in release.images if item.platform == config.platform}
    state.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest = {'schema': 'ama-candidate-deployment-v1', 'candidate': config.candidate,
        'status': 'deploying', 'acceptance': 'not_run', 'code_sha': config.code_sha,
        'config_sha256': _fingerprint(config), 'protocol': PROTOCOL, 'images': images,
        'release_sha256': config.release_sha256, 'identity_kind': release.identity_kind,
        'tool_schema_sha256': client.tool_schema_sha256, 'data': client.data.model_dump(),
        'created_at': datetime.now(timezone.utc).isoformat(), 'shared_promotion': 'not_requested'}
    generated = {'compose.json': compose, 'server.json': server.model_dump(by_alias=True, exclude_none=True),
                 'readiness.json': client.model_dump(by_alias=True)}
    manifest['files'] = {name: _sha(_json(value)) for name, value in generated.items()}
    _write(state / 'manifest.json', manifest)
    try:
        for name, value in generated.items():
            _write(state / name, value)
        # Non-root container must read just these files; parent directory remains private.
        (state / 'server.json').chmod(0o444)
        (state / 'readiness.json').chmod(0o444)
        _compose(state, 'up', '-d', '--no-build', '--pull', 'never', env=env,
                 timeout=config.ready_timeout_seconds + 30)
        _ready(config, state, client, wait=True)
    except BaseException:
        manifest.update(status='failed', category='candidate_deployment_failed')
        _write(state / 'manifest.json', manifest)
        raise
    manifest.update(status='ready', verified_at=datetime.now(timezone.utc).isoformat(),
                    readiness_scope='authenticated_info_and_negative_endpoint')
    _write(state / 'manifest.json', manifest)
    return manifest


def status(config, state):
    manifest = _owned(config, state)
    try:
        _, _, client = plan(config, state)
        _ready(config, state, client, wait=False)
    except BaseException:
        _write(state / 'health.json', {'status': 'not_ready', 'category': 'candidate_not_ready',
                                      'health_checked_at': datetime.now(timezone.utc).isoformat()})
        raise
    health = {'status': 'ready', 'health_checked_at': datetime.now(timezone.utc).isoformat()}
    _write(state / 'health.json', health)
    return {**manifest, **health}


def stop(config, state):
    manifest = _owned(config, state)
    # Compose still requires the interpolation variable; no secret is needed to remove containers.
    env = {**os.environ, config.token_env: os.environ.get(config.token_env, 'unused-for-stop')}
    try:
        _compose(state, 'down', '--timeout', str(config.stop_grace_seconds), env=env,
                 timeout=config.stop_grace_seconds + 30)
    except BaseException:
        manifest.update(status='stop_failed', category='candidate_stop_failed')
        _write(state / 'manifest.json', manifest)
        raise
    manifest.update(status='stopped', stopped_at=datetime.now(timezone.utc).isoformat())
    manifest.pop('category', None)
    _write(state / 'manifest.json', manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ama deployment', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    context = sub.add_parser('context', help='export committed, allowlisted image context')
    context.add_argument('--repo', type=Path, required=True)
    context.add_argument('--code-sha', required=True)
    context.add_argument('--output', type=Path, required=True)
    build = sub.add_parser('build', help='build and export both roles from committed context, one archive per CPU platform')
    build.add_argument('--context', type=Path, required=True)
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--platform', action='append', choices=['linux/arm64', 'linux/amd64'], required=True)
    publish = sub.add_parser('publish', help='atomically publish verified image archives to NAS')
    publish.add_argument('--manifest', type=Path, required=True)
    publish.add_argument('--manifest-sha256', required=True)
    publish.add_argument('--releases-dir', type=Path, required=True)
    publish.add_argument('--release-id', required=True)
    importer = sub.add_parser('import', help='verify NAS archive bytes, load and inspect actual image IDs')
    importer.add_argument('--manifest', type=Path, required=True)
    importer.add_argument('--manifest-sha256', required=True)
    importer.add_argument('--platform', choices=['linux/arm64', 'linux/amd64'], required=True)
    for name in ('plan', 'deploy', 'status', 'stop'):
        command = sub.add_parser(name)
        command.add_argument('--config', type=Path, required=True)
        command.add_argument('--state-dir', type=Path, required=True)
    for name in ('promote', 'rollback', 'reconcile'):
        command = sub.add_parser(name, help='acceptance-gated shared tools change')
        command.add_argument('--config', type=Path, required=True)
        command.add_argument('--state-dir', type=Path, required=True)
        if name == 'reconcile':
            command.add_argument('--once', action='store_true', required=True)
        if name == 'promote':
            command.add_argument('--receipt', type=Path, required=True)
            command.add_argument('--report', type=Path, required=True)
            command.add_argument('--candidate-config', type=Path, required=True)
            command.add_argument('--candidate-state', type=Path, required=True)
    try:
        args = parser.parse_args(argv)
        if args.command == 'context':
            result = export_context(args.repo, args.code_sha, args.output)
        elif args.command == 'build':
            result = build_images(args.context, args.output, args.platform)
        elif args.command == 'publish':
            result = publish_release(args.manifest, args.manifest_sha256, args.releases_dir, args.release_id)
        elif args.command == 'import':
            result = import_release(args.manifest, args.manifest_sha256, args.platform)
        elif args.command in {'promote', 'rollback', 'reconcile'}:
            from .promotion import load_operator_config, promote, rollback, reconcile
            shared = load_operator_config(args.config)
            if args.command == 'promote':
                result = promote(shared, args.state_dir, receipt_path=args.receipt,
                    report_path=args.report, candidate_config_path=args.candidate_config,
                    candidate_state=args.candidate_state)
            elif args.command == 'rollback':
                result = rollback(shared, args.state_dir)
            else:
                result = reconcile(shared, args.state_dir)
        else:
            config = CandidateConfig.model_validate(json.loads(args.config.read_text()))
            state = args.state_dir
            if args.command == 'plan':
                compose, _, client = plan(config, state)
                result = {'status': 'planned', 'acceptance': 'not_run', 'candidate': config.candidate,
                    'code_sha': config.code_sha, 'release_sha256': config.release_sha256,
                    'protocol': PROTOCOL, 'data': client.data.model_dump(),
                    'mounts': len(compose['services']['tools']['volumes']), 'readiness': 'not_checked'}
            elif args.command == 'deploy':
                result = deploy(config, state)
            else:
                result = globals()[args.command](config, state)
        # Detailed private manifest is intentionally not echoed.
        print(json.dumps({k: v for k, v in result.items() if k not in {'images', 'config_sha256'}}, indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, KeyError, TypeError) as exc:
        category = exc.category if isinstance(exc, RemoteError) else 'deployment_configuration_invalid'
        shared = 'args' in locals() and args.command in {'promote', 'rollback', 'reconcile'}
        print(json.dumps({'stage': 'shared_promotion' if shared else 'candidate_deployment',
                          'status': 'failed' if shared and category in {
                              'shared_change_failed', 'shared_rollback_failed', 'candidate_not_ready'} else 'blocked', 'acceptance': 'not_run',
                          'category': category}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
