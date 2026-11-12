#!/usr/bin/env python3
"""Install reviewed DGX operator files and a systemd service, without starting it."""
import argparse
import json
import os
from pathlib import Path
import pwd
import re
import stat

DEST = Path('/etc/ama/ci')
FILES = ('ci.json', 'site.json', 'execution.json', 'models.json', 'candidate.json')
SECRET_NAMES = {'DGX_API_KEY', 'AMA_STEP5_REAL_CDM_TOKEN'}


def validate(staging, runtime):
    for name in (*FILES, 'runner-env.json'):
        path = staging / name
        if path.is_symlink() or not path.is_file():
            raise ValueError('Missing or symlink staging file: ' + name)
        json.loads(path.read_text())
    operator = json.loads((staging / 'ci.json').read_text())
    execution = json.loads((staging / 'execution.json').read_text())
    candidate = json.loads((staging / 'candidate.json').read_text())
    environment = json.loads((staging / 'runner-env.json').read_text())
    if set(environment) != SECRET_NAMES or any(not isinstance(v, str) or not v for v in environment.values()):
        raise ValueError('Runner environment must contain exactly the configured credentials')
    expected = {'output_root': str(runtime / 'runs'),
                'site_config': str(DEST / 'site.json'), 'execution_config': str(DEST / 'execution.json')}
    if any(operator.get(key) != value for key, value in expected.items()):
        raise ValueError('Unexpected operator paths')
    if execution.get('model_config_file') != str(DEST / 'models.json'):
        raise ValueError('Unexpected model configuration path')
    tools = operator['tools']
    if (tools.get('transport') != 'local' or tools.get('python') != str(runtime / 'venv/bin/python')
            or tools.get('token_file') != str(runtime / 'secrets/candidate.token')
            or tools.get('pinned_config') != str(DEST / 'candidate.json')):
        raise ValueError('Expected local DGX candidate configuration')
    if candidate.get('token_env') not in environment:
        raise ValueError('Candidate credential is missing')
    nas = Path(operator['nas_root']).resolve()
    if runtime.resolve().is_relative_to(nas) or nas.is_relative_to(runtime.resolve()):
        raise ValueError('Runtime must be separate from NAS')
    return environment, candidate['token_env']


def install_bytes(data, destination, uid, gid, mode):
    if destination.is_symlink():
        raise ValueError('Symlink destination rejected')
    temporary = destination.with_name(destination.name + '.installing')
    with temporary.open('xb') as stream:
        os.fchmod(stream.fileno(), mode)
        os.fchown(stream.fileno(), uid, gid)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(destination)


def service(user, uid, runtime):
    return f'''[Unit]
Description=AMA on-demand DGX regression runner
After=network-online.target user@{uid}.service
Wants=network-online.target

[Service]
User={user}
WorkingDirectory={runtime}/actions-runner
ExecStart={runtime}/venv/bin/python /etc/ama/ci/start_dgx_ci.py
Environment=PATH=/usr/local/bin:/usr/bin:/bin
Environment=DOCKER_HOST=unix:///run/user/{uid}/docker.sock
UMask=0077
NoNewPrivileges=true
Restart=on-failure
RestartSec=15
TimeoutStopSec=90
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--staging', type=Path, required=True)
    parser.add_argument('--user', default='aignitelab')
    parser.add_argument('--runtime', type=Path, default=Path('/home/aignitelab/ama-ci-runtime'))
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not re.fullmatch(r'[a-z_][a-z0-9_-]*', args.user):
        parser.error('Invalid service user')
    if not args.runtime.is_absolute() or not re.fullmatch(r'/[A-Za-z0-9_./-]+', str(args.runtime)):
        parser.error('Expected an absolute runtime path without whitespace')
    environment, candidate_env = validate(args.staging, args.runtime)
    if args.check_only:
        print('DGX staging structure valid; host readiness requires separate checks.')
        return
    if os.geteuid() != 0 or os.uname().sysname != 'Linux':
        parser.error('Installation requires sudo on Linux')
    account = pwd.getpwnam(args.user)
    socket = Path(f'/run/user/{account.pw_uid}/docker.sock')
    if not socket.exists() or not stat.S_ISSOCK(socket.stat().st_mode) or socket.stat().st_uid != account.pw_uid:
        parser.error('Start the service user rootless Docker daemon first')
    for path, uid, gid, mode in (
            (args.runtime, account.pw_uid, account.pw_gid, 0o700),
            (args.runtime / 'runs', account.pw_uid, account.pw_gid, 0o700),
            (args.runtime / 'secrets', account.pw_uid, account.pw_gid, 0o700),
            (DEST, 0, account.pw_gid, 0o750)):
        if any(parent.is_symlink() for parent in (path, *path.parents)):
            raise ValueError('Symlink installation directory rejected')
        path.mkdir(parents=True, exist_ok=True)
        os.chown(path, uid, gid)
        path.chmod(mode)
    for name in FILES:
        install_bytes((args.staging / name).read_bytes(), DEST / name, 0, account.pw_gid, 0o640)
    install_bytes(Path(__file__).with_name('start_dgx_ci.py').read_bytes(), DEST / 'start_dgx_ci.py', 0, 0, 0o755)
    install_bytes((args.staging / 'runner-env.json').read_bytes(), args.runtime / 'secrets/runner-env.json',
                  account.pw_uid, account.pw_gid, 0o600)
    install_bytes(environment[candidate_env].encode(), args.runtime / 'secrets/candidate.token',
                  account.pw_uid, account.pw_gid, 0o600)
    install_bytes(service(args.user, account.pw_uid, args.runtime).encode(),
                  Path('/etc/systemd/system/ama-ci.service'), 0, 0, 0o644)
    print('Installed DGX configuration and ama-ci.service. Start it after reviewing host readiness.')


if __name__ == '__main__':
    main()
