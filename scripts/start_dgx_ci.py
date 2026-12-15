#!/usr/bin/env python3
"""检查配置、凭据和依赖，再启动 DGX runner。"""
import json
import os
from pathlib import Path
import subprocess

CONFIG = Path('/etc/ama/ci')


def check_config_permissions():
    # 配置及父目录由 root 管理，任务代码不能改写。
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
    allowed = ({'AMA_STEP5_REAL_CDM_TOKEN'}, {'DGX_API_KEY', 'AMA_STEP5_REAL_CDM_TOKEN'})
    if set(environment) not in allowed or any(
            not isinstance(value, str) or not value for value in environment.values()):
        raise SystemExit('Runner credential names invalid.')
    # 固定使用当前用户的 rootless Docker，避免误连系统 Docker。
    os.environ['DOCKER_HOST'] = f'unix:///run/user/{os.getuid()}/docker.sock'
    # 在子进程中限时检查，避免 NAS 卡住时阻塞 runner 启动。
    manifest = Path(operator['nas_root']) / 'processed/ama_benchmark/regression/mimic-cdm/open_qa/sample/manifest.json'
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
