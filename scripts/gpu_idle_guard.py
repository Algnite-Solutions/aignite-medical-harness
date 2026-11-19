#!/usr/bin/env python3
"""Machine-local GPU occupancy watchdog; no GPT scheduler or model generation."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import urllib.request

SCRIPT = '/ossfs/workspace/gpu_load_test.py'
STOP = threading.Event()


class IdleWindow:
    def __init__(self, threshold=1800, maximum_gap=45):
        self.threshold, self.maximum_gap = threshold, maximum_gap
        self.since = self.last = None

    def update(self, now, *, zero, busy=False, occupied=False):
        if self.last is not None and now - self.last > self.maximum_gap:
            self.since = None
        self.last = now
        if busy or occupied or not zero:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since >= self.threshold

    def reset(self):
        self.since = self.last = None


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def processes():
    rows = {}
    for folder in Path('/proc').iterdir():
        if not folder.name.isdigit():
            continue
        try:
            stat = (folder/'stat').read_text().rsplit(')', 1)[1].split()
            rows[int(folder.name)] = {
                'parent': int(stat[1]), 'state': stat[0], 'start': stat[19],
                'args': (folder/'cmdline').read_bytes().split(b'\0')}
        except (OSError, ValueError, IndexError):
            continue
    return rows


def descendants(roots, rows):
    found = set(roots)
    while True:
        expanded = found | {p for p, r in rows.items() if r['parent'] in found}
        if expanded == found:
            return found
        found = expanded


def occupancy(rows):
    return {p for p, r in rows.items() if SCRIPT.encode() in r['args'] and r['state'] != 'Z'}


def command(args):
    return subprocess.check_output(args, text=True, timeout=10)


def compute_pids(raw):
    lines = [p.strip() for p in raw.splitlines() if p.strip()]
    if any(not p.isdigit() for p in lines):
        raise ValueError('GPU compute PID metrics unreadable')
    return {int(p) for p in lines}


def snapshot(config, rows):
    assert os.uname().nodename == config['hostname'], 'Machine identity changed'
    raw = command(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu',
                   '--format=csv,noheader,nounits'])
    gpu = {int(r[0]): {'uuid': r[1].strip(), 'utilization': int(r[2])}
           for r in csv.reader(raw.splitlines())}
    expected = {int(k): v for k, v in config['gpu_uuids'].items()}
    assert set(gpu) == set(expected), 'Allocated GPU inventory changed'
    assert all(gpu[p]['uuid'] == uuid and 0 <= gpu[p]['utilization'] <= 100
               for p, uuid in expected.items()), 'GPU metrics or UUID changed'
    owners = occupancy(rows)
    occupied = descendants(owners, rows)
    models = {p for p, r in rows.items() if b'sglang.launch_server' in r['args']}
    embeddings = {p for p, r in rows.items()
                  if any(a.endswith(b'/serve_embedding.py') for a in r['args'])}
    known = occupied | descendants(models | embeddings, rows)
    compute = compute_pids(command([
        'nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'
    ]))
    training = {p for p, r in rows.items() if p not in occupied and any(
        word in b' '.join(r['args']) for word in
        (b'torchrun', b'deepspeed', b'train.py', b'torch.distributed.run'))}
    reasons = []
    if compute - known:
        reasons.append('unknown_gpu_compute')
    if training:
        reasons.append('training_process')
    loads = {}
    # No model processes before installation is different from a loading model.
    if models:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for port in config['model_ports']:
            try:
                with opener.open(f'http://127.0.0.1:{port}/v1/loads', timeout=2) as response:
                    aggregate = json.load(response)['aggregate']
                values = {k: aggregate[k] for k in
                          ('total_running_reqs', 'total_waiting_reqs', 'total_reqs')}
                assert all(type(v) in (int, float) and v >= 0 for v in values.values())
                loads[str(port)] = values
                if any(values.values()):
                    reasons.append('model_requests')
            except Exception:
                reasons.append('model_loading_or_probe_unavailable')
    return {'gpu': gpu, 'occupancy_pids': sorted(owners), 'model_ports': loads,
            'busy': bool(reasons), 'reasons': sorted(set(reasons)),
            'unknown_compute_pids': sorted(compute - known),
            'zero': all(v['utilization'] == 0 for v in gpu.values())}


def stop_occupancy(rows, roots):
    """Signal only verified occupancy parents and their captured descendants."""
    roots = set(roots) & occupancy(rows)
    owned = descendants(roots, rows)
    def alive(pid):
        try:
            stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            return stat[0] != 'Z' and stat[19] == rows[pid]['start']
        except (OSError, KeyError, IndexError):
            return False
    for pid in roots:
        if alive(pid):
            os.kill(pid, signal.SIGTERM)
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline and any(alive(p) for p in owned):
        time.sleep(.25)
    for pid in owned:
        if alive(pid):
            os.kill(pid, signal.SIGTERM)
    remaining = [p for p in owned if alive(p)]
    return {'signaled': sorted(owned), 'remaining_after_grace': remaining}


def start_occupancy(config, directory):
    # Recheck immediately before spawn; one watchdog owns the instance lock.
    rows = processes()
    state = snapshot(config, rows)
    if state['busy'] or not state['zero'] or state['occupancy_pids']:
        return {'status': 'start_cancelled_state_changed'}
    python, script = Path(config['occupancy_python']), Path(SCRIPT)
    assert python.is_file() and script.is_file(), 'Occupancy runtime missing'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(config['gpu_uuids']),
               LD_LIBRARY_PATH=config['library_prefix'] + os.environ.get('LD_LIBRARY_PATH', ''))
    log = directory / ('occupancy_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '.log')
    with log.open('ab', buffering=0) as stream:
        child = subprocess.Popen([str(python), '-u', SCRIPT], stdin=subprocess.DEVNULL,
                                 stdout=stream, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    for pidfile in ['/ossfs/workspace/gpu_load_test.pid'] + config.get('extra_pidfiles', []):
        Path(pidfile).write_text(str(child.pid) + '\n')
    STOP.wait(8)
    rows = processes()
    healthy = child.poll() is None and child.pid in occupancy(rows)
    worker_count = 0
    for pid in descendants({child.pid}, rows) - {child.pid}:
        try:
            if any(os.path.realpath(fd).startswith('/dev/nvidia')
                   for fd in Path(f'/proc/{pid}/fd').iterdir()):
                worker_count += 1
        except OSError:
            pass
    healthy = healthy and worker_count == len(config['gpu_uuids'])
    if not healthy:
        stop_occupancy(rows, {child.pid})
    return {'status': 'occupancy_started' if healthy else 'occupancy_start_failed',
            'pid': child.pid, 'gpu_workers': worker_count, 'log': str(log)}


def run(config, directory):
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory/'watchdog.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('GPU watchdog already running')
    logger = logging.getLogger('gpu_idle_guard')
    logger.setLevel(logging.INFO)
    logger.addHandler(RotatingFileHandler(directory/'watchdog.log', maxBytes=2*1024**2, backupCount=3))
    policy = IdleWindow(config.get('idle_seconds', 1800), config.get('poll_seconds', 15)*3)
    save(directory/'watchdog.pid.json', {'pid': os.getpid(), 'started_at': stamp()})
    previous = None
    while not STOP.is_set():
        rows = processes()
        try:
            state = snapshot(config, rows)
            now = time.monotonic()
            trigger = policy.update(now, zero=state['zero'], busy=state['busy'],
                                    occupied=bool(state['occupancy_pids']) and not state['zero'])
            if state['busy'] and state['occupancy_pids']:
                action = {'status': 'yielding_to_actual_task',
                          **stop_occupancy(rows, state['occupancy_pids'])}
            elif trigger:
                if state['occupancy_pids']:
                    stop_occupancy(rows, state['occupancy_pids'])
                action = start_occupancy(config, directory)
                policy.reset()
            else:
                action = {'status': 'observing_inactive_occupancy' if state['occupancy_pids'] and state['zero'] else
                          'occupancy_running' if state['occupancy_pids'] else
                          'actual_task_or_uncertain' if state['busy'] else 'observing_idle'}
            value = {**state, **action, 'time': stamp(), 'watchdog_pid': os.getpid(),
                     'idle_seconds': 0 if policy.since is None else max(0, now-policy.since),
                     'threshold_seconds': policy.threshold, 'workflow': config['workflow']}
        except Exception as exc:
            policy.reset()
            owners = occupancy(rows)
            stopped = stop_occupancy(rows, owners) if owners else {}
            value = {'status': 'uncertain_no_occupancy', 'time': stamp(),
                     'error': type(exc).__name__ + ': ' + str(exc), 'stopped': stopped,
                     'watchdog_pid': os.getpid(), 'workflow': config['workflow']}
        save(directory/'status.json', value)
        signature = (value['status'], tuple(value.get('reasons', [])), value.get('error'))
        if signature != previous:
            logger.info(json.dumps(value))
            previous = signature
        STOP.wait(config.get('poll_seconds', 15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--once', action='store_true', help='Read-only diagnostic; never starts/stops occupancy')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.once:
        print(json.dumps(snapshot(config, processes()), indent=2))
        return
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())
    run(config, args.config.parent)


if __name__ == '__main__':
    main()
