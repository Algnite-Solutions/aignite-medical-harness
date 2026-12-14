"""Shared synthetic helpers extracted without changing their behavior."""
import json
from pathlib import Path
import subprocess
import pytest
from pydantic import ValidationError
from ama import deployment as d
from ama import container_images as ci
from ama.remote_tools.data import initialize
from ama.remote_tools.protocol import RemoteError
from tests.support.initialization import prepared

@pytest.fixture
def candidate(tmp_path, monkeypatch):
    _, _, init = prepared(tmp_path)
    registered = initialize(init)
    config = d.CandidateConfig.model_validate({'schema': 'ama-tools-candidate-v1',
        'candidate': 'candidate-test', 'code_sha': 'a' * 40,
        'release_manifest': str(make_release(tmp_path / 'release')),
        'release_sha256': ci.digest(tmp_path / 'release/release.json'),
        'platform': 'linux/arm64', 'data_directory': init.output_directory,
        'registration_sha256': registered['registration_sha256'],
        'token_env': 'TEST_CANDIDATE_TOKEN', 'host_port': 18080})
    monkeypatch.setattr(ci, '_run', fake_docker(config))
    return config, tmp_path / 'private-state'

BASE = 'python:3.12-slim-bookworm@sha256:' + 'b' * 64

def make_release(directory):
    directory.mkdir()
    images = []
    for role, number in [('harness', '2'), ('tools', '1')]:
        archive = directory / f'ama-{role}-arm64.tar'
        archive.write_bytes(b'archive ' + role.encode())
        images.append({'role': role, 'platform': 'linux/arm64', 'image_id': 'sha256:' + number * 64,
                       'archive': archive.name, 'archive_sha256': ci.digest(archive), 'archive_bytes': archive.stat().st_size})
    manifest = {'schema': 'ama-image-release-v1', 'status': 'complete', 'code_sha': 'a' * 40,
        'context_sha256': 'c' * 64, 'base_image': BASE, 'protocol': 'ama-tools-v1',
        'dependency_locks': {role: 'd' * 64 for role in ('build', 'harness', 'tools')},
        'images': images, 'identity_kind': 'docker-image-id-and-archive-sha256'}
    ci._write(directory / 'release.json', manifest)
    return directory / 'release.json'

def image_inspection(config, role, **changes):
    release = ci.read_release(config.release_manifest, config.release_sha256)
    item = next(item for item in release.images if item.role == role)
    labels = {'org.opencontainers.image.revision': config.code_sha,
              'org.ama.image.role': role, 'org.ama.protocol': 'ama-tools-v1',
              'org.ama.context.sha256': release.context_sha256, 'org.ama.base.image': release.base_image,
              'org.ama.dependencies.sha256': release.dependency_locks[role],
              'org.ama.build-dependencies.sha256': release.dependency_locks['build']}
    value = {'Config': {'Labels': labels}, 'Os': 'linux', 'Architecture': 'arm64', 'Id': item.image_id}
    value.update(changes)
    return json.dumps([value]).encode()

def fake_docker(config):
    def run(command, **kwargs):
        if command[:3] == ['docker', 'image', 'inspect']:
            return image_inspection(config, 'tools' if command[-1] == 'sha256:' + '1' * 64 else 'harness')
        return b''
    return run

def make_git_export(tmp_path):
    repo = tmp_path / 'repo'; repo.mkdir()
    files = {'pyproject.toml': b'project', 'deploy/Dockerfile': ('ARG PYTHON_IMAGE=' + BASE).encode(), '.dockerignore': b'**',
        'deploy/locks/build.txt': b'build', 'deploy/locks/tools.txt': b'tools',
        'deploy/locks/harness.txt': b'harness', 'src/ama/__init__.py': b'original',
        'src/ama/evaluation/grading_prompts.yaml': b'diagnosis: example',
        'src/ama/evaluation/private.yaml': b'PRIVATE',
        '.env': b'PRIVATE KEY', 'local_data/cases.jsonl': b'PRIVATE CASE',
        'src/ama/credentials.json': b'PRIVATE IN PACKAGE'}
    for name, content in files.items():
        path = repo / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
    for args in [['init', '-q'], ['add', '.'], ['-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                                              'commit', '-qm', 'fixture']]:
        subprocess.run(['git', '-C', str(repo), *args], check=True)
    sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD']).decode().strip()
    (repo / 'src/ama/__init__.py').write_text('uncommitted modification')
    return repo, sha

def fake_builder(context, calls):
    manifest = json.loads((context / 'context-manifest.json').read_text())
    images = {}
    def run(command, **kwargs):
        calls.append(command)
        if command[:3] == ['docker', 'buildx', 'build']:
            tag = command[command.index('--tag') + 1]
            role = command[command.index('--target') + 1]
            platform = command[command.index('--platform') + 1]
            image_id = 'sha256:' + ci._sha(tag.encode())
            value = {'Id': image_id, 'Os': 'linux', 'Architecture': platform.split('/')[1],
                     'Config': {'Labels': {'org.opencontainers.image.revision': manifest['code_sha'],
                         'org.ama.image.role': role, 'org.ama.protocol': 'ama-tools-v1',
                         'org.ama.context.sha256': ci.digest(context / 'context-manifest.json'),
                         'org.ama.base.image': BASE,
                         'org.ama.dependencies.sha256': manifest['files'][f'deploy/locks/{role}.txt'],
                         'org.ama.build-dependencies.sha256': manifest['files']['deploy/locks/build.txt']}}}
            images[tag] = value; images[image_id] = value
        elif command[:3] == ['docker', 'image', 'inspect']:
            return json.dumps([images[command[-1]]]).encode()
        elif command[:3] == ['docker', 'image', 'save']:
            Path(command[command.index('--output') + 1]).write_bytes(b'Docker save ' + command[-1].encode())
        return b''
    return run
