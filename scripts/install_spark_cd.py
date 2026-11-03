#!/usr/bin/env python3
"""First-install only, root operator setup. Never starts/enables CD or deploys tools.

Execute a reviewed copy on Spark with an offline wheelhouse and a trusted ama
wheel digest. Existing installation/configuration is deliberately not replaced.
"""
import argparse
import grp
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shutil
import subprocess


BASE = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def plain_file(value):
    path = Path(value).absolute()
    if path.is_symlink() or not path.is_file():
        raise ValueError('regular input file required')
    return path


def install_file(source, target, mode, gid=0):
    with target.open('xb') as stream:
        stream.write(source.read_bytes())
    os.chown(target, 0, gid)
    target.chmod(mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wheel', required=True, type=Path)
    parser.add_argument('--wheel-sha256', required=True)
    parser.add_argument('--wheelhouse', required=True, type=Path)
    parser.add_argument('--shared-config', required=True, type=Path)
    parser.add_argument('--site-config', required=True, type=Path)
    parser.add_argument('--env-file', required=True, type=Path,
                        help='private file containing AMA_CD_GITHUB_TOKEN and AMA_SHARED_TOOLS_TOKEN; never printed')
    args = parser.parse_args()
    if os.geteuid() != 0:
        parser.error('run this reviewed installer with sudo; it does not start the timer')
    user = pwd.getpwnam('xsuper')
    group = grp.getgrnam('xsuper')
    wheel, shared, site, env = map(plain_file, [args.wheel, args.shared_config, args.site_config, args.env_file])
    if not re.fullmatch('[0-9a-f]{64}', args.wheel_sha256) or hashlib.sha256(wheel.read_bytes()).hexdigest() != args.wheel_sha256:
        parser.error('wheel digest mismatch')
    if not args.wheelhouse.is_dir() or args.wheelhouse.is_symlink():
        parser.error('offline wheelhouse directory required')
    config = json.loads(shared.read_text())
    if (config.get('schema') != 'ama-tools-shared-v1'
            or config.get('site_config_file') != '/etc/ama/regression-site.json'
            or config.get('candidates_directory') != '/home/xsuper/ama-ci-runtime/candidates'
            or config.get('github_token_env') != 'AMA_CD_GITHUB_TOKEN'
            or config.get('token_env') != 'AMA_SHARED_TOOLS_TOKEN'):
        parser.error('reviewed Spark config paths and token variable names required')
    json.loads(site.read_text())  # Preserve original bytes for the CI site digest.
    if env.stat().st_mode & 0o077:
        parser.error('credential input must have permissions 0600 or stricter')
    destinations = [Path(p) for p in ['/opt/ama-operator', '/etc/ama', '/var/lib/ama',
        '/etc/systemd/system/ama-tools-cd.service', '/etc/systemd/system/ama-tools-cd.timer']]
    if any(p.exists() or p.is_symlink() for p in destinations):
        parser.error('first install only: destination exists; review upgrades separately')
    # No mutation until input checks and basic host capabilities have passed.
    run('/usr/bin/python3', '-c', 'import venv')
    run('systemctl', '--version')
    run('docker', 'version', '--format', '{{.Server.Version}}')
    lock = plain_file(BASE / 'deploy/locks/tools.txt')
    units = {name: plain_file(BASE / 'deploy/systemd' / name)
             for name in ['ama-tools-cd.service', 'ama-tools-cd.timer']}
    run('/usr/bin/python3', '-m', 'venv', '/opt/ama-operator')
    pip = '/opt/ama-operator/bin/python'
    run(pip, '-m', 'pip', 'install', '--no-index', '--find-links', str(args.wheelhouse.absolute()),
        '--require-hashes', '--only-binary=:all:', '-r', str(lock))
    run(pip, '-m', 'pip', 'install', '--no-index', '--no-deps', str(wheel))
    run('/opt/ama-operator/bin/ama', 'deployment', '--help')
    etc = Path('/etc/ama'); etc.mkdir(mode=0o750); os.chown(etc, 0, group.gr_gid)
    install_file(shared, etc / 'cd.json', 0o640, group.gr_gid)
    install_file(site, etc / 'regression-site.json', 0o640, group.gr_gid)
    install_file(env, etc / 'cd.env', 0o600)
    state = Path('/var/lib/ama'); state.mkdir(mode=0o750); os.chown(state, 0, group.gr_gid)
    private = state / 'shared'; private.mkdir(mode=0o700); os.chown(private, user.pw_uid, group.gr_gid)
    for name, source in units.items():
        install_file(source, Path('/etc/systemd/system') / name, 0o644)
    run('systemctl', 'daemon-reload')
    # Installation alone never enables or starts scheduling or switches tools.
    print(json.dumps({'status': 'installed', 'timer_started': False, 'timer_enabled': False,
                      'shared_promotion': 'not_run', 'operator_user': 'xsuper'}))


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError):
        raise SystemExit('Installation failed; inspect root-owned partial installation before retrying. No timer was started.') from None
