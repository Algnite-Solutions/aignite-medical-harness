#!/usr/bin/env python3
"""Start the DGX listener with reviewed configuration and private credentials."""
import json
import os
from pathlib import Path
import subprocess

CONFIG = Path('/etc/ama/ci')


def check_config_permissions():
    for name in ('ci.json', 'site.json', 'execution.json', 'models.json', 'candidate.json'):
        path = CONFIG / name
        for entry in (path, *path.parents):
            if entry.is_symlink() or not entry.exists():
                raise SystemExit('Runner configuration missing or symlinked.')
            info = entry.stat()
            if info.st_uid != 0 or info.st_mode & 0o022:
                raise SystemExit('Runner configuration permissions invalid.')


def main():
    check_config_permissions()
    operator = json.loads((CONFIG / 'ci.json').read_text())
    runtime = Path(operator['output_root']).parent
    secret = runtime / 'secrets/runner-env.json'
    if secret.is_symlink() or secret.stat().st_uid != os.getuid() or secret.stat().st_mode & 0o077:
        raise SystemExit('Runner credential file permissions invalid.')
    environment = json.loads(secret.read_text())
    if set(environment) != {'DGX_API_KEY', 'AMA_STEP5_REAL_CDM_TOKEN'} or any(
            not isinstance(value, str) or not value for value in environment.values()):
        raise SystemExit('Runner credential names invalid.')
    os.environ['DOCKER_HOST'] = f'unix:///run/user/{os.getuid()}/docker.sock'
    # A bounded child prevents a stalled NAS read from wedging the listener.
    manifest = Path(operator['nas_root']) / 'processed/ama-evaluation/mimic-cxr/sample/manifest.json'
    try:
        result = subprocess.run(
            ['/usr/bin/stat', str(manifest)], stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, timeout=10)
        if result.returncode:
            raise SystemExit('Runner blocked: NAS manifest unavailable.')
        subprocess.run(['docker', 'info'], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True, timeout=10)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        raise SystemExit('Runner blocked: NAS or Docker unavailable.') from None
    os.umask(0o077)
    os.environ.update(environment)
    runner = runtime / 'actions-runner'
    os.chdir(runner)
    os.execv('/bin/bash', ['/bin/bash', str(runner / 'run.sh')])


if __name__ == '__main__':
    main()
