"""Run conditions shared across directories; directory names do not disable tests."""
from functools import lru_cache
import os
import shutil
import subprocess

from tests.support import REPO


@lru_cache(maxsize=1)
def compose_available():
    docker = shutil.which('docker')
    if docker is None:
        return False
    try:
        return subprocess.run([docker, 'compose', 'version'], capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def skip_reason(item):
    if item.get_closest_marker('api') and os.environ.get('RUN_API_TESTS') != '1':
        return 'real provider calls require explicit RUN_API_TESTS=1'
    if item.get_closest_marker('compose') and not compose_available():
        return 'Docker Compose parser unavailable; no daemon is required'
    if (item.get_closest_marker('upstream_medagentbench')
            and not (REPO.parent / 'MedAgentBench/src/server/tasks/medagentbench/refsol.py').is_file()):
        return 'upstream MedAgentBench checkout is required for differential tests'
    return None
