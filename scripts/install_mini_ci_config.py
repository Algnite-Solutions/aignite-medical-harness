#!/usr/bin/env python3
"""Install reviewed private mini configuration; never start the runner."""
import argparse
import json
import os
from pathlib import Path
import plistlib
import pwd

FILES = ('ci.json', 'site.json', 'execution.json', 'models.json', 'candidate.json', 'ssh_config', 'known_hosts')
DEST = Path('/usr/local/etc/ama')
RUNTIME = Path('/Users/leahai/ama-ci-runtime')
SECRET_NAMES = {'DGX_API_KEY', 'AMA_STEP5_REAL_CDM_TOKEN'}


def validate(staging):
    for name in (*FILES, 'runner-env.json'):
        path = staging / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing or symlink staging file: ' + name)
        if name.endswith('.json'):
            json.loads(path.read_text())
    env = json.loads((staging / 'runner-env.json').read_text())
    if set(env) not in ({'AMA_STEP5_REAL_CDM_TOKEN'}, SECRET_NAMES) or any(not isinstance(v, str) or not v for v in env.values()):
        raise ValueError('Runner environment requires exactly the tools token and optional DGX key')
    ci = json.loads((staging / 'ci.json').read_text())
    if ci['output_root'] != str(RUNTIME / 'runs') or ci['site_config'] != str(DEST / 'site.json'):
        raise ValueError('Unexpected operator paths')
    return env


def directory(path, uid, gid, mode):
    if path.is_symlink():
        raise ValueError('Symlink destination rejected')
    path.mkdir(parents=True, exist_ok=True)
    os.chown(path, uid, gid)
    path.chmod(mode)


def install(source, destination, uid, gid, mode):
    if destination.is_symlink():
        raise ValueError('Symlink destination rejected')
    temporary = destination.with_name(destination.name + '.installing')
    if temporary.exists() or temporary.is_symlink():
        raise ValueError('Stale installation file exists')
    with temporary.open('xb') as target:
        os.fchmod(target.fileno(), mode)
        os.fchown(target.fileno(), uid, gid)
        target.write(source.read_bytes())
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    validate(args.staging)
    if args.check_only:
        print('Staging structure valid; NAS, installation and runner readiness are not implied.')
        return
    if os.geteuid() != 0:
        parser.error('Installation requires sudo; --check-only does not.')
    account = pwd.getpwnam('leahai')
    # Do not repair permissions of broad shared parent directories implicitly.
    for path in (Path('/usr'), Path('/usr/local')):
        if path.is_symlink() or path.stat().st_uid != 0 or path.stat().st_mode & 0o022:
            raise ValueError('Trusted configuration parent is not root-owned and non-writable: ' + str(path))
    etc = Path('/usr/local/etc')
    if not etc.exists():
        directory(etc, 0, 0, 0o755)
    if etc.is_symlink() or etc.stat().st_uid != 0 or etc.stat().st_mode & 0o022:
        raise ValueError('Untrusted /usr/local/etc')
    for path in (RUNTIME, RUNTIME / 'secrets', RUNTIME / 'logs'):
        directory(path, account.pw_uid, account.pw_gid, 0o700)
    directory(DEST, 0, account.pw_gid, 0o750)
    for name in FILES:
        install(args.staging / name, DEST / name, 0, account.pw_gid, 0o640)
    install(args.staging / 'runner-env.json', RUNTIME / 'secrets/runner-env.json', account.pw_uid, account.pw_gid, 0o600)
    install(Path(__file__).with_name('start_mini_ci.py'), DEST / 'start_mini_ci.py', 0, account.pw_gid, 0o750)
    plist = {
        'Label': 'org.aignite.ama-ci', 'UserName': 'leahai',
        'ProgramArguments': [str(RUNTIME / 'venv/bin/python'), str(DEST / 'start_mini_ci.py')],
        'WorkingDirectory': str(RUNTIME / 'actions-runner'),
        'RunAtLoad': False, 'KeepAlive': False,
        'EnvironmentVariables': {'HOME': '/Users/leahai', 'PATH': '/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin', 'DOCKER_HOST': 'unix:///Users/leahai/.orbstack/run/docker.sock',
            'https_proxy': 'http://127.0.0.1:7897', 'http_proxy': 'http://127.0.0.1:7897',
            'HTTPS_PROXY': 'http://127.0.0.1:7897', 'HTTP_PROXY': 'http://127.0.0.1:7897',
            'no_proxy': '127.0.0.1,localhost,10.214.105.106', 'NO_PROXY': '127.0.0.1,localhost,10.214.105.106'},
        'StandardOutPath': str(RUNTIME / 'logs/runner.stdout.log'),
        'StandardErrorPath': str(RUNTIME / 'logs/runner.stderr.log'),
        'Umask': 0o077,
    }
    target = Path('/Library/LaunchDaemons/org.aignite.ama-ci.plist')
    if target.is_symlink():
        raise ValueError('Symlink launchd file rejected')
    target.write_bytes(plistlib.dumps(plist))
    os.chown(target, 0, 0)
    target.chmod(0o644)
    print('Installed configuration and launchd definition. Runner remains stopped.')


if __name__ == '__main__':
    main()
