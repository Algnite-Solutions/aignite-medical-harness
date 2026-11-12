"""Committed image contexts and hash-verified Docker archives distributed through NAS.

Image IDs identify local Docker image configurations, archive hashes identify
transport bytes. Neither is described as a registry manifest digest.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from pydantic import Field, model_validator

from .regression.inputs import digest, no_symlinks
from .remote_tools.protocol import PROTOCOL, RemoteError, Strict

SHA = r'^[0-9a-f]{40}$'
HASH = r'^[0-9a-f]{64}$'
IMAGE_ID = r'^sha256:[0-9a-f]{64}$'
PLATFORMS = {'linux/arm64', 'linux/amd64'}


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2).encode() + b'\n'


def _run(command, *, env=None, timeout=120):
    try:
        return subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=env, timeout=timeout).stdout
    except (subprocess.SubprocessError, OSError):
        raise RemoteError('container_command_failed') from None


def _write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Archive(Strict):
    role: str = Field(pattern=r'^(harness|tools)$')
    platform: str = Field(pattern=r'^linux/(arm64|amd64)$')
    image_id: str = Field(pattern=IMAGE_ID)
    archive: str = Field(pattern=r'^ama-(harness|tools)-(arm64|amd64)\.tar$')
    archive_sha256: str = Field(pattern=HASH)
    archive_bytes: int = Field(gt=0)


class Release(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-image-release-v1$')
    status: str = Field(pattern='^complete$')
    code_sha: str = Field(pattern=SHA)
    context_sha256: str = Field(pattern=HASH)
    base_image: str = Field(pattern=r'^python:[a-z0-9.-]+@sha256:[0-9a-f]{64}$')
    protocol: str = Field(pattern='^ama-tools-v1$')
    dependency_locks: dict[str, str]
    images: list[Archive]
    identity_kind: str = Field(pattern='^docker-image-id-and-archive-sha256$')

    @model_validator(mode='after')
    def complete(self):
        keys = {(item.role, item.platform) for item in self.images}
        platforms = {item.platform for item in self.images}
        if (not platforms or len(keys) != len(self.images)
                or keys != {(role, platform) for role in ('harness', 'tools') for platform in platforms}
                or any(item.archive != f'ama-{item.role}-{item.platform.split("/")[1]}.tar' for item in self.images)
                or set(self.dependency_locks) != {'build', 'harness', 'tools'}
                or any(not re.fullmatch(HASH, value) for value in self.dependency_locks.values())):
            raise ValueError('release_incomplete')
        return self


def read_release(path, expected_sha256, *, verify_archives=False, platform=None):
    path = Path(path)
    no_symlinks(path)
    raw = path.read_bytes()
    if not re.fullmatch(HASH, expected_sha256) or _sha(raw) != expected_sha256:
        raise RemoteError('release_manifest_identity_mismatch')
    release = Release.model_validate(json.loads(raw))
    if platform is not None and platform not in {item.platform for item in release.images}:
        raise RemoteError('release_platform_missing')
    if verify_archives:
        for item in release.images:
            if platform is not None and item.platform != platform:
                continue
            archive = path.parent / item.archive
            no_symlinks(archive)
            if archive.stat().st_size != item.archive_bytes or digest(archive) != item.archive_sha256:
                raise RemoteError('image_archive_identity_mismatch')
    return release


def export_context(repo: Path, code_sha: str, output: Path):
    """Only allowlisted blobs from the specified commit; no working-tree data or .git."""
    if not re.fullmatch(SHA, code_sha):
        raise RemoteError('code_sha_invalid')
    tree = _run(['git', '-C', str(repo), 'ls-tree', '-rz', '--full-tree', code_sha])
    required = {'pyproject.toml', 'deploy/Dockerfile', 'deploy/locks/build.txt',
                'deploy/locks/harness.txt', 'deploy/locks/tools.txt', '.dockerignore'}
    assets = {'src/ama/importers/pathvqa-source.lock.json',
              'src/ama/_vendor/automedbench_report/LICENSE', 'src/ama/_vendor/automedbench_report/SOURCE.json'}
    selected = {}
    for record in tree.split(b'\0'):
        if not record:
            continue
        metadata, raw_path = record.split(b'\t', 1)
        name = raw_path.decode()
        if name not in required | assets and not (name.startswith('src/ama/') and name.endswith('.py')):
            continue
        mode, kind, blob = metadata.decode().split()
        if kind != 'blob' or mode not in {'100644', '100755'}:
            raise RemoteError('unsafe_context_file')
        selected[name] = _run(['git', '-C', str(repo), 'cat-file', 'blob', blob])
    if not required <= selected.keys():
        raise RemoteError('committed_build_files_missing')
    manifest = {'schema': 'ama-image-context-v1', 'code_sha': code_sha,
                'files': {name: _sha(data) for name, data in sorted(selected.items())}}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in selected.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    # The private context stays 0700; its bind-mounted code must be readable
    # by the container's non-root user even under the runner's 0077 umask.
    source = output / 'src'
    for path in (source, *source.rglob('*')):
        path.chmod(0o755 if path.is_dir() else 0o444)
    (output / 'context-manifest.json').write_bytes(_json(manifest))
    return {'status': 'exported', 'code_sha': code_sha, 'context_sha256': _sha(_json(manifest)),
            'files': len(selected)}


def inspect_image(item: Archive, release: Release):
    value = json.loads(_run(['docker', 'image', 'inspect', item.image_id]))[0]
    labels = value.get('Config', {}).get('Labels') or {}
    if (value.get('Id') != item.image_id or value.get('Os', '') + '/' + value.get('Architecture', '') != item.platform
            or labels.get('org.opencontainers.image.revision') != release.code_sha
            or labels.get('org.ama.image.role') != item.role or labels.get('org.ama.protocol') != release.protocol
            or labels.get('org.ama.context.sha256') != release.context_sha256
            or labels.get('org.ama.base.image') != release.base_image
            or labels.get('org.ama.dependencies.sha256') != release.dependency_locks[item.role]
            or labels.get('org.ama.build-dependencies.sha256') != release.dependency_locks['build']):
        raise RemoteError('image_identity_mismatch')
    return item.model_dump()


def build_images(context, output, platforms):
    """Build/load each CPU platform locally, then save by actual ID; never push/pull a release."""
    if not platforms or len(platforms) != len(set(platforms)) or set(platforms) - PLATFORMS:
        raise RemoteError('platform_invalid')
    no_symlinks(context)
    raw = (context / 'context-manifest.json').read_bytes()
    manifest = json.loads(raw)
    sha = manifest['code_sha']
    if manifest['schema'] != 'ama-image-context-v1' or not re.fullmatch(SHA, sha):
        raise RemoteError('context_invalid')
    if {str(p.relative_to(context)) for p in context.rglob('*') if p.is_file()} != set(manifest['files']) | {'context-manifest.json'}:
        raise RemoteError('context_drift')
    for name, expected in manifest['files'].items():
        path = context / name
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise RemoteError('context_invalid')
        no_symlinks(path)
        if digest(path) != expected:
            raise RemoteError('context_drift')
    base = re.search(r'^ARG PYTHON_IMAGE=(python:[a-z0-9.-]+@sha256:[0-9a-f]{64})$',
                     (context / 'deploy/Dockerfile').read_text(), flags=re.M)
    if not base:
        raise RemoteError('pinned_base_image_missing')
    locks = {role: manifest['files'][f'deploy/locks/{role}.txt'] for role in ('build', 'harness', 'tools')}
    result = {'schema': 'ama-image-release-v1', 'status': 'building', 'code_sha': sha,
        'context_sha256': _sha(raw), 'base_image': base[1], 'protocol': PROTOCOL,
        'dependency_locks': locks, 'images': [], 'identity_kind': 'docker-image-id-and-archive-sha256'}
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write(output / 'build-state.json', {'status': 'building', 'code_sha': sha})
    try:
        for platform in platforms:
            arch = platform.split('/')[1]
            for role in ('harness', 'tools'):
                tag = f'ama-{role}:{sha}-{arch}'  # A local convenience only; never trusted on import/deploy.
                _run(['docker', 'buildx', 'build', '--file', str(context / 'deploy/Dockerfile'),
                    '--target', role, '--platform', platform, '--build-arg', f'CODE_SHA={sha}',
                    '--build-arg', f'CONTEXT_SHA256={result["context_sha256"]}',
                    '--build-arg', f'LOCK_SHA256={locks[role]}', '--build-arg', f'BUILD_LOCK_SHA256={locks["build"]}',
                    '--tag', tag, '--provenance=false', '--load', str(context)], timeout=3600)
                image = json.loads(_run(['docker', 'image', 'inspect', tag]))[0]
                if not re.fullmatch(IMAGE_ID, image['Id']):
                    raise RemoteError('image_id_missing')
                archive = output / f'ama-{role}-{arch}.tar'
                _run(['docker', 'image', 'save', '--output', str(archive), image['Id']], timeout=600)
                result['images'].append({'role': role, 'platform': platform, 'image_id': image['Id'],
                    'archive': archive.name, 'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size})
        result['status'] = 'complete'
        release = Release.model_validate(result)
        for item in release.images:
            inspect_image(item, release)
        _write(output / 'release.json', result)
        _write(output / 'build-state.json', {'status': 'complete', 'code_sha': sha})
    except BaseException:
        (output / 'release.json').unlink(missing_ok=True)
        _write(output / 'build-state.json', {'status': 'failed', 'code_sha': sha})
        raise
    return {'status': 'exported', 'code_sha': sha, 'release_sha256': digest(output / 'release.json'),
            'images': len(result['images']), 'identity_kind': result['identity_kind']}


def publish_release(source, expected_sha256, releases_directory, release_id):
    """Copy only verified archives/manifest; stage on the same filesystem and rename once."""
    release = read_release(source, expected_sha256, verify_archives=True)
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,79}', release_id):
        raise RemoteError('release_id_invalid')
    root = Path(releases_directory)
    no_symlinks(root)
    if not root.is_absolute() or not root.is_dir():
        raise RemoteError('release_directory_invalid')
    destination = root / release_id
    lock = root / ('.' + release_id + '.publish-lock')
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    staged = None
    try:
        if destination.exists():
            raise RemoteError('release_exists')
        staged = Path(tempfile.mkdtemp(prefix='.' + release_id + '-', dir=root))
        for name in ['release.json', *(item.archive for item in release.images)]:
            original = Path(source) if name == 'release.json' else Path(source).parent / name
            with original.open('rb') as incoming, (staged / name).open('xb') as outgoing:
                shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
                outgoing.flush()
                os.fsync(outgoing.fileno())
        read_release(staged / 'release.json', expected_sha256, verify_archives=True)
        for path in staged.iterdir():
            path.chmod(0o444)
        # Keep owner write/search for portable directory rename (including macOS/NAS).
        # Consumers use a read-only NAS identity/mount; the publisher never replaces releases.
        staged.chmod(0o755)
        if destination.exists():
            raise RemoteError('release_exists')
        staged.rename(destination)
        staged = None
    finally:
        if staged is not None:
            staged.chmod(0o700)
            shutil.rmtree(staged)
        os.close(lock_fd)
        lock.unlink()
    return {'status': 'published', 'release_id': release_id, 'release_sha256': expected_sha256,
            'code_sha': release.code_sha, 'images': len(release.images)}


def import_release(source, expected_sha256, platform):
    release = read_release(source, expected_sha256, verify_archives=True, platform=platform)
    selected = [item for item in release.images if item.platform == platform]
    for item in selected:
        _run(['docker', 'image', 'load', '--input', str(Path(source).parent / item.archive)], timeout=600)
        inspect_image(item, release)
    return {'status': 'imported', 'release_sha256': expected_sha256, 'code_sha': release.code_sha,
            'platform': platform, 'images': len(selected), 'identity_kind': release.identity_kind}
