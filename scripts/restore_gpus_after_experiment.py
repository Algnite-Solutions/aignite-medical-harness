#!/usr/bin/env python3
"""Restore verified idle GPU occupancy after a completed local experiment."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import urllib.request

BUSY = {'running', 'preparing', 'cancelling', 'finishing', 'starting', 'queued'}
ROUTES = ['sessions', 'search/runs', 'medthink/runs', 'tool-tests',
          'medagentbench/runs', 'medagentbench-search/runs']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def complete(root):
    """A stale exit marker alone must never trigger occupancy."""
    if not (root / 'exit.json').is_file():
        return False
    progress, outcome = read(root / 'progress.json'), read(root / 'exit.json')
    return (outcome.get('code') == 0 and progress.get('status') == 'completed'
            and progress.get('expected_cases', 0) > 0
            and progress.get('completed_cases') == progress['expected_cases'])


def active_ui(value):
    if isinstance(value, dict):
        if value.get('active') or value.get('active_ids') or value.get('busy'):
            return True
        if value.get('status') in BUSY:
            return True
        return any(active_ui(v) for v in value.values() if isinstance(v, (dict, list)))
    if isinstance(value, list):
        return any(active_ui(v) for v in value)
    return False


def ui_state(port):
    # A refused listener means there is no server on this port. Timeouts and
    # malformed/unreadable state remain uncertain and block occupancy.
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=2):
            pass
    except ConnectionRefusedError:
        return {'status': 'no_listener', 'port': port}
    except OSError as exc:
        return {'status': 'uncertain', 'port': port, 'error': str(exc)}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for route in ROUTES:
            with opener.open(f'http://127.0.0.1:{port}/api/{route}', timeout=5) as response:
                if active_ui(json.load(response)):
                    return {'status': 'busy', 'port': port, 'route': route}
        return {'status': 'idle', 'port': port}
    except Exception as exc:
        return {'status': 'uncertain', 'port': port, 'error': str(exc)}


def check_local(repo, hosts, ui_ports, root=None):
    from ama.web_replicas import actual_batch_hosts
    commands = subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines()
    if root is not None:
        for command in commands:
            try:
                parts = shlex.split(command)
            except ValueError:
                continue
            if '--supervise' in parts and str(root) in parts:
                return {'status': 'experiment_supervisor_finishing'}
    blocked = actual_batch_hosts(commands, set(hosts)) & set(hosts)
    if blocked:
        return {'status': 'actual_batch', 'hosts': sorted(blocked)}
    states = [ui_state(port) for port in ui_ports]
    if any(s['status'] not in {'idle', 'no_listener'} for s in states):
        return {'status': 'ui_busy_or_uncertain', 'ui': states}
    return {'status': 'idle', 'ui': states}


def run(root, repo, output, hosts, ui_ports, poll=30):
    sys.path.insert(0, str(repo / 'src'))
    from ama.web_gpu import handoff
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'controller.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not complete(root):
            save(output / 'status.json', {'status': 'waiting_for_experiment',
                                         'hosts': hosts, 'no_model_calls': True})
            time.sleep(poll)
        restored = {}
        while len(restored) < len(hosts):
            try:
                local = check_local(repo, hosts, ui_ports, root)
            except Exception as exc:
                local = {'status': 'uncertain', 'error': str(exc)}
            if local['status'] != 'idle':
                save(output / 'status.json', {'status': 'waiting_for_actual_tasks',
                                             'local': local, 'restored': restored})
                time.sleep(poll)
                continue
            pending = [host for host in hosts if host not in restored]
            # Each remote handoff independently verifies workflow identity,
            # compute ownership, empty model queues, and two idle GPU samples.
            def restore(host):
                try:
                    return handoff(repo, 'restore', host=host)
                except Exception as exc:
                    return {'status': 'uncertain', 'error': str(exc)}
            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                values = list(pool.map(restore, pending))
            event = {'time': datetime.now(timezone.utc).isoformat(), 'local': local,
                     'hosts': dict(zip(pending, values))}
            for host, result in event['hosts'].items():
                if result['status'] in {'occupancy_started', 'occupancy_already_running'}:
                    if all(result.get('gpu', {}).values()) and len(result.get('gpu', {})) == 4:
                        restored[host] = result
            with (output / 'events.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')
            save(output / 'status.json', {'status': 'completed' if len(restored) == len(hosts)
                                         else 'waiting_for_safe_restore', 'time': event['time'],
                                         'restored': restored, 'last_attempt': event,
                                         'no_model_calls': True})
            if len(restored) < len(hosts):
                time.sleep(poll)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--hosts', nargs='+', default=['h20', 'l20', 'l20x'])
    parser.add_argument('--ui-ports', nargs='+', type=int, default=[7860, 7861])
    args = parser.parse_args()
    run(args.root.resolve(), args.repo.resolve(), args.output.resolve(), args.hosts, args.ui_ports)
