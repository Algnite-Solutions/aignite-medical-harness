#!/usr/bin/env python3
"""Fail-closed launcher installed as root-owned operator code."""
import json
import os
from pathlib import Path
import subprocess
import sys

RUNTIME = Path('/Users/leahai/ama-ci-runtime')
CONFIG = Path('/usr/local/etc/ama')


def check_config_permissions():
    for name in ('ci.json', 'site.json', 'execution.json', 'models.json', 'candidate.json', 'ssh_config', 'known_hosts'):
        path = CONFIG / name
        for item in (path, *path.parents):
            if item.is_symlink() or not item.exists() or item.stat().st_uid != 0 or item.stat().st_mode & 0o022:
                raise SystemExit('Runner configuration permissions invalid.')


def main():
    check_config_permissions()
    # Probe NFS in a child: a stuck kernel read must not start the listener.
    manifest = '/Volumes/nas-data/processed/ama_benchmark/regression/mimic-cdm/open_qa/sample/manifest.json'
    try:
        result = subprocess.run([sys.executable, '-c', 'import os,sys; os.stat(sys.argv[1])', manifest], timeout=10, capture_output=True)
    except subprocess.TimeoutExpired:
        raise SystemExit('Runner blocked: NAS stat timeout.')
    if result.returncode:
        raise SystemExit('Runner blocked: NAS manifest unavailable.')
    secret = RUNTIME / 'secrets/runner-env.json'
    if secret.is_symlink() or secret.stat().st_uid != os.getuid() or secret.stat().st_mode & 0o077:
        raise SystemExit('Runner credential file permissions invalid.')
    environment = json.loads(secret.read_text())
    allowed = ({'AMA_STEP5_REAL_CDM_TOKEN'}, {'DGX_API_KEY', 'AMA_STEP5_REAL_CDM_TOKEN'})
    if set(environment) not in allowed or any(not isinstance(v, str) or not v for v in environment.values()):
        raise SystemExit('Runner credential names invalid.')
    os.umask(0o077)
    os.environ.update(environment)
    os.chdir(RUNTIME / 'actions-runner')
    os.execv('/bin/bash', ['/bin/bash', str(RUNTIME / 'actions-runner/run.sh')])


if __name__ == '__main__':
    main()
