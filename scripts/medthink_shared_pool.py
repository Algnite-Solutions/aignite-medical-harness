#!/usr/bin/env python3
"""Resume a frozen MedThink experiment with a shared inference replica pool.

The frozen Agent, prompts, scoring and retry rules are imported unchanged.
Request routing, concurrent case count and group execution order are recorded overrides.
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import threading

from scripts import medthink_batch as batch


class ReplicaPool:
    """Reserve the least busy replica; rotate ties independently of model role."""

    def __init__(self, endpoints):
        self.endpoints = tuple(endpoints)
        if not self.endpoints or len(set(self.endpoints)) != len(self.endpoints):
            raise ValueError('Provide distinct replica endpoints')
        self.active = [0] * len(self.endpoints)
        self.cursor = 0
        self.lock = threading.Lock()

    @contextmanager
    def reserve(self):
        with self.lock:
            order = [(self.cursor + i) % len(self.endpoints) for i in range(len(self.endpoints))]
            index = min(order, key=lambda i: self.active[i])
            self.active[index] += 1
            self.cursor = (index + 1) % len(self.endpoints)
            selected = {'endpoint': self.endpoints[index],
                        'active_requests': dict(zip(self.endpoints, self.active))}
        try:
            yield selected
        finally:
            with self.lock:
                self.active[index] -= 1


class SharedPoolModel(batch.RecordedModel):
    pool = None
    revision = None

    def complete(self, history, tools=None, *, tool_choice=None):
        original = self.config['base_url']
        with self.pool.reserve() as routing:
            self.config['base_url'] = routing['endpoint']
            try:
                self.event(kind='provider_route', execution_revision=self.revision,
                           configured_endpoint=original, **routing)
                return super().complete(history, tools, tool_choice=tool_choice)
            finally:
                self.config['base_url'] = original


def run_experiment(root, workers, group_order, stop_event=None):
    """Bound the submitted work so a stop request drains only active cases."""
    root = Path(root).resolve()
    stop_event = stop_event or threading.Event()
    lock = (root / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    results = []
    try:
        manifest = batch.read(root / 'experiment.json')
        if len(group_order) != len(manifest['groups']) or set(group_order) != set(manifest['groups']):
            raise ValueError('Group order must contain every experiment group exactly once')
        batch.verify_tree(root / 'snapshot', manifest['source_snapshot_sha256'])
        batch.verify_tree(root / 'inputs', manifest['input_sha256'])
        if batch.sha(root / 'ama.json') != manifest['model_config_sha256']:
            raise ValueError('Frozen model config changed')
        for path in sorted(root.glob('groups/*/*/repeat-*/result.json')):
            if batch.sha(path) != path.with_name('result.sha256').read_text().strip():
                raise ValueError(f'Changed result: {path}')
            result = batch.read(path)
            for attempt in result['attempts']:
                directory = path.parent / attempt['directory']
                batch.verify_tree(directory, batch.read(directory / 'checksums.json'))
            results.append(result)
        completed = {(r['group'], r['case_id'], r['repeat']) for r in results}
        batch.write_json(root / 'process.json', {
            'pid': os.getpid(), 'started_at': batch.now(), 'workers': workers,
            'group_order': group_order, 'graceful_stop': 'SIGTERM or SIGINT drains active cases',
        })
        print(json.dumps({'event': 'started', 'time': batch.now(), 'root': str(root),
                          'workers': workers, 'group_order': group_order,
                          'completed': len(results), 'expected': manifest['expected_runs']}), flush=True)

        def persist(group):
            summary = batch.aggregate(manifest, results)
            batch.write_json(root / 'summary.json', summary)
            progress = {k: summary[k] for k in ('status', 'completed', 'expected', 'updated_at')}
            progress['active_group'] = group
            batch.write_json(root / 'progress.json', progress)

        for group in group_order:
            if stop_event.is_set():
                break
            persist(group)
            jobs = iter((group, case, repeat) for repeat in range(1, manifest['repeats'] + 1)
                        for case in manifest['case_ids'] if (group, case, repeat) not in completed)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                pending = {}

                def submit_one():
                    if stop_event.is_set():
                        return
                    job = next(jobs, None)
                    if job:
                        pending[executor.submit(batch.run_job, root, *job)] = job

                for _ in range(workers):
                    submit_one()
                while pending:
                    done, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)
                    for future in done:
                        pending.pop(future)
                        result = future.result()
                        results.append(result)
                        persist(group)
                        print(json.dumps({'event': 'sample_completed', 'time': batch.now(),
                              'group': result['group'], 'case_id': result['case_id'],
                              'repeat': result['repeat'], 'f1': result['f1'],
                              'failure': result.get('failure'), 'completed': len(results),
                              'expected': manifest['expected_runs']}), flush=True)
                        submit_one()
        if len(results) == manifest['expected_runs']:
            batch.write_json(root / 'results.json', results)
            persist(None)
        else:
            batch.write_json(root / 'progress.json', {
                'status': 'stopped', 'completed': len(results), 'expected': manifest['expected_runs'],
                'reason': 'Graceful stop requested; active cases drained', 'updated_at': batch.now(),
            })
    except BaseException as exc:
        batch.write_json(root / 'progress.json', {
            'status': 'stopped', 'completed': len(results), 'error': f'{type(exc).__name__}: {exc}',
            'updated_at': batch.now(),
        })
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--revision', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    root, revision = args.out.resolve(), args.revision.resolve()
    manifest = batch.read(revision / 'manifest.json')
    if batch.sha(Path(__file__)) != manifest['runner_sha256']:
        raise ValueError('Execution revision runner has changed')
    if Path(batch.__file__).resolve() != root / 'snapshot/scripts/medthink_batch.py':
        raise ValueError('The runner must import the original frozen experiment code')
    if args.workers != manifest['after']['workers']:
        raise ValueError('Worker count differs from the recorded execution revision')
    models = batch.read(root / 'ama.json')['models']
    configs = [models[name] for name in ('qwen35', 'qwen35-b')]
    if {k: v for k, v in configs[0].items() if k != 'base_url'} != {
            k: v for k, v in configs[1].items() if k != 'base_url'}:
        raise ValueError('Shared replicas must have identical model and sampling configuration')
    endpoints = manifest['after']['shared_endpoints']
    group_order = manifest['after']['group_order']
    SharedPoolModel.pool = ReplicaPool(endpoints)
    SharedPoolModel.revision = manifest['id']
    batch.RecordedModel = SharedPoolModel
    batch.write_json(root / 'active_execution.json', {
        'revision': manifest['id'], 'revision_manifest': str(revision / 'manifest.json'),
        'workers': args.workers, 'routing': 'least_active_requests_rotating_ties',
        'shared_endpoints': endpoints, 'roles': ['main_agent', 'image_expert'],
        'group_order': group_order,
        'activated_at': batch.now(),
    })
    print(json.dumps({'event': 'execution_revision', 'revision': manifest['id'],
                      'workers': args.workers, 'shared_endpoints': endpoints}), flush=True)
    stop_event = threading.Event()
    def request_stop(signum, frame):
        stop_event.set()
        print(json.dumps({'event': 'draining', 'time': batch.now(), 'signal': signum}), flush=True)
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    run_experiment(root, args.workers, group_order, stop_event)


if __name__ == '__main__':
    main()
