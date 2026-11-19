"""Start verified SSH forwards and the CPU-only loopback gateway router."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / 'local_data/aistudio/current_confidence_hosts.json'
STATE = REPO / 'local_data/aistudio/confidence_pool_runtime'


def request_health(port):
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(f'http://127.0.0.1:{port}/health', timeout=5) as response:
        return json.load(response)


def main(action, config_path=CONFIG):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text())
    state_dir = STATE if config_path.resolve() == CONFIG.resolve() else STATE / config_path.stem
    state_dir.mkdir(parents=True, exist_ok=True)
    if action == 'start':
        for host in config['hosts']:
            ssh = host['ssh_port']
            control = host.get('control_socket', '/tmp/ama-confidence-pool-' + host['workflow'] + '.sock')
            check = ['ssh', '-S', control, '-O', 'check', '-p', str(ssh), '127.0.0.1']
            if subprocess.run(check, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
                cmd = ['ssh', '-fN', '-M', '-S', control, '-p', str(ssh),
                    '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=accept-new',
                    '-o', 'ExitOnForwardFailure=yes', '-o', 'ConnectTimeout=10',
                    '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3']
                for local, remote in host['forwards'].items():
                    cmd += ['-L', f'127.0.0.1:{local}:127.0.0.1:{remote}']
                subprocess.run(cmd + ['127.0.0.1'], check=True)
            else:
                # Add newly requested forwards without replacing an active SSH master.
                for local, remote in host['forwards'].items():
                    with socket.socket() as probe:
                        probe.settimeout(.3)
                        exists = probe.connect_ex(('127.0.0.1', int(local))) == 0
                    if not exists:
                        subprocess.run(['ssh', '-S', control, '-p', str(ssh), '-O', 'forward',
                            '-L', f'127.0.0.1:{local}:127.0.0.1:{remote}', '127.0.0.1'], check=True)
            backend = request_health(host['gateway'].rsplit(':', 1)[1])
            assert backend['artifact_identity'] == config['artifact_identity']
        try:
            health = request_health(config['pool_port'])
            assert health['service_version'] == 'confidence-gateway-pool-v1'
        except OSError:
            cmd = [sys.executable, str(REPO / 'scripts/confidence_gateway_pool.py'), '--config', str(config_path)]
            process = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=(state_dir / 'pool.log').open('ab'),
                stderr=subprocess.STDOUT, start_new_session=True)
            (state_dir / 'launch.json').write_text(json.dumps({'pid': process.pid, 'command': cmd}, indent=2))
            deadline = time.time() + 20
            while True:
                try:
                    health = request_health(config['pool_port'])
                    break
                except OSError:
                    if process.poll() is not None or time.time() > deadline:
                        raise RuntimeError('Gateway pool did not start')
                    time.sleep(.5)
    health = request_health(config['pool_port'])
    print(json.dumps({'status': health['status'], 'healthy_replicas': sum(r['ready'] for r in health['replicas']),
        'workflows': sorted({r['workflow'] for r in health['replicas']}),
        'expert_count': health.get('expert_count'), 'exposed_tools': health.get('exposed_tools')}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=('start', 'status'))
    p.add_argument('--config', type=Path, default=CONFIG)
    args = p.parse_args()
    main(args.action, args.config)
