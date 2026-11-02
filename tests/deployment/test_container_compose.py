from tests.support import REPO
"""Parse the shipped Compose with Docker's actual parser; no daemon is required."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.compose
def test_compose_tmpfs_options_remain_one_mount_per_service():
    docker = shutil.which('docker')
    root = REPO
    env = {**os.environ, 'AMA_RUN_PROJECT': 'ama-compose-parse-test',
           'AMA_HARNESS_IMAGE': 'sha256:' + 'a' * 64, 'AMA_PLATFORM': 'linux/arm64',
           'AMA_MODEL': 'parser-test-model', 'AMA_MODEL_CONFIG': '/not-mounted/ama.json',
           'AMA_INPUTS': '/not-mounted/inputs', 'AMA_ARTIFACTS': '/not-mounted/artifacts',
           'AMA_RUNS': '/not-mounted/runs'}
    parsed = subprocess.run([docker, 'compose', '--env-file', '/dev/null', '-f',
                             str(root / 'deploy/compose.yaml'), '--profile', '*', 'config', '--format', 'json'],
                            env=env, capture_output=True, check=True, timeout=15)
    services = json.loads(parsed.stdout)['services']
    for service in ('infer', 'score'):
        mounts = services[service]['tmpfs']
        assert len(mounts) == 1
        destination, options = mounts[0].split(':', 1)
        assert destination == '/tmp'
        assert set(options.split(',')) == {'rw', 'noexec', 'nosuid', 'size=32m',
                                           'uid=10001', 'gid=10001', 'mode=0700'}
