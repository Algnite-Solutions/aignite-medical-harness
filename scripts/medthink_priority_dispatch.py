"""Resume frozen search with a metric-completion barrier and current GPU routing."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import urllib.request


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def key(job):
    return tuple(job[k] for k in ('metric', 'depth', 'case_id', 'repeat'))


def operational_interruption(result):
    return (result.get('stop') in {'request_budget', 'error'}
            and 'Search stopped by user' in (result.get('error') or ''))


def infrastructure_failure(result, source_root):
    """Keep dependency outages separate from scientific search failures."""
    if result.get('stop') == 'final_answer':
        return False
    trace = Path(source_root) / result['attempt_path'] / 'trace.jsonl'
    if not trace.exists():
        raise ValueError('Missing trace for failure classification: ' + str(trace))
    for line in trace.read_text().splitlines():
        event = json.loads(line)
        if (event['kind'] in {'branch_error', 'job_error', 'model_error'}
                and 'no healthy replica after bounded recovery wait' in (event.get('error') or '')):
            return True
        if event['kind'] == 'metric_evaluation' and not event.get('usable'):
            if any('model connection failed:' in (s.get('error') or '') for s in event.get('samples', [])):
                return True
            if any('evaluator failed:' in (s.get('error') or '') and
                   any(term in s['error'] for term in ('URLError', 'TimeoutError', 'ConnectionError', 'HTTPError'))
                   for s in event.get('samples', [])):
                return True
    return False


def dependencies_ready(pool, plan):
    if not any(row['enabled'] for row in pool.snapshot().values()):
        return False
    try:
        url = plan['embed_url'].split('/v1/')[0] + '/v1/models'
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=3) as stream:
            return any(row['id'] == 'all-MiniLM-L6-v2' for row in json.load(stream)['data'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def select_pending(jobs, completed, priority):
    """Finish every priority job before any new non-priority dispatch."""
    outstanding = [j for j in jobs if key(j) not in completed]
    preferred = [j for j in outstanding if j['metric'] in priority]
    active = preferred if preferred else outstanding
    # Interleave depths over cases, rather than finishing all d1 before d2/d3.
    return sorted(active, key=lambda j: (int(j['case_id'].rsplit('-', 1)[-1]), j['depth'], j['repeat']))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_runtime(revision):
    setup = read(revision / 'revision.json')
    original = Path(setup['original_experiment'])
    for relative, expected in read(original / 'manifest.json')['files_sha256'].items():
        if sha(original / relative) != expected:
            raise ValueError('Original frozen file changed: ' + relative)
    for path, expected in read(revision / 'preserved_result_checksums.json').items():
        if sha(path) != expected:
            raise ValueError('Original completed result changed: ' + path)
    code = original / 'snapshot'
    sys.path[:0] = [str(code / 'src'), str(code / 'search-depth')]
    import run_metrics_v2 as runtime
    # Only host ownership and routing are updated. Agent, prompts, tools,
    # generation, metric and selection remain imported from the frozen source.
    repo = Path(setup['runtime_repo'])
    for name in ('web_gpu', 'web_replicas'):
        path = repo / 'src/ama' / (name + '.py')
        if sha(path) != setup['transport_source_checksums'][str(path)]:
            raise ValueError('Routing source changed: ' + str(path))
        load_module('ama.' + name, path)
    from ama.web_replicas import WebReplicas
    return runtime, WebReplicas, original


def execute(revision):
    R, Pool, original = load_runtime(revision)
    plan = read(revision / 'plan.json')
    setup = read(revision / 'revision.json')
    R.configure_proxy(plan['tool_proxy'])
    soft, hard = __import__('resource').getrlimit(__import__('resource').RLIMIT_NOFILE)
    __import__('resource').setrlimit(__import__('resource').RLIMIT_NOFILE,
                                   (min(8192, hard) if hard != -1 else 8192, hard))
    rows = {r['id']: r for r in read(original / 'inputs/cases.json')}
    stopped = threading.Event()
    # Stop dispatch without cancelling an in-flight search or its next API call.
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.set())
    pool = Pool(Path(setup['runtime_repo']), plan['web_pool'])
    lock = (revision / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save(revision / 'worker.json', {'pid': os.getpid(), 'started_at': now()})
    selected = {}
    origins = {}
    interrupted = []
    live_roots = {Path(actor['root']) for actor in setup.get('draining_workers', [])}
    for job in plan['jobs']:
        for source in [original, *[Path(p) for p in setup.get('resume_sources', [])], revision]:
            if source in live_roots and not (R.job_folder(source, job) / 'result.json').exists():
                continue
            previous = R.saved_job(source, job)
            if previous is None:
                continue
            if operational_interruption(previous) or infrastructure_failure(previous, source):
                interrupted.append({'job': job, 'source_result': str(R.job_folder(source, job) / 'result.json'),
                                    'source_sha256': sha(R.job_folder(source, job) / 'result.json'),
                                    'treatment': 'Preserved operational/dependency failure; no final answer resampled. Recovery uses new revision storage.'})
            else:
                selected[key(job)] = previous
                origins[key(job)] = str(R.job_folder(source, job) / 'result.json')
    save(revision / 'operational_interruptions.json', interrupted)
    save(revision / 'reused_results.json', [{'job': list(k), 'source_result': origins[k], 'sha256': sha(origins[k])} for k in selected])
    preparation = pool.begin('semantic-priority-batch')
    save(revision / 'gpu_preparation.json', preparation)
    control = read(revision / 'runtime_control.json')
    inflight = {}
    task_ids = set()
    failure = None
    dependency_failure = False
    legacies = setup.get('draining_workers', [setup['draining_worker']] if setup.get('draining_worker') else [])
    excluded_live = set()
    dependency_paused = False

    def publish():
        results = [selected[key(j)] for j in plan['jobs'] if key(j) in selected]
        priority = control['priority_metrics']
        priority_jobs = [j for j in plan['jobs'] if j['metric'] in priority]
        done_priority = [selected[key(j)] for j in priority_jobs if key(j) in selected]
        counts = {str(d): sum(r['metric'] in priority and r['depth'] == d for r in results) for d in plan['depths']}
        state = {'status': 'blocked_infrastructure' if dependency_failure else 'draining' if stopped.is_set() else 'paused_dependency' if dependency_paused else 'running', 'updated_at': now(),
                 'completed': len(results), 'expected': plan['expected_jobs'],
                 'priority_metrics': priority, 'priority_completed': len(done_priority), 'priority_expected': len(priority_jobs),
                 'priority_by_depth': counts, 'active': list(inflight.values()),
                 'workers': control['workers'], 'replicas': pool.snapshot(),
                 'original_results_reused': sum(not Path(origins[k]).is_relative_to(revision) for k in selected),
                 'operational_interruptions_excluded': len(interrupted)}
        if legacies:
            state['legacy_draining_workers'] = [actor['pid'] for actor in legacies] if excluded_live else []
            state['legacy_excluded_jobs'] = len(excluded_live)
            state['total_active_trajectories'] = len(inflight) + len(excluded_live)
        save(revision / 'results.json', results)
        save(revision / 'summary.json', R.summarize(plan, results))
        save(revision / 'progress.json', state)
        save(revision / 'result_sources.json', [{'identity': list(k), 'path': origins[k], 'sha256': sha(origins[k])} for k in selected])
        if len(done_priority) == len(priority_jobs):
            priority_plan = {**plan, 'metrics': priority, 'expected_jobs': len(priority_jobs)}
            save(revision / 'priority_results.json', done_priority)
            summary = R.summarize(priority_plan, done_priority)
            save(revision / 'priority_summary.json', summary)
            if not (revision / 'priority_completed.json').exists():
                save(revision / 'priority_completed.json', {'finished_at': now(), 'summary': summary})
        return state

    try:
        with ThreadPoolExecutor(max_workers=32, thread_name_prefix='semantic-priority') as executor:
            while True:
                control = read(revision / 'runtime_control.json')
                excluded_live = set()
                for legacy in legacies:
                    command = subprocess.run(['ps', '-p', str(legacy['pid']), '-o', 'command='],
                                             capture_output=True, text=True).stdout.strip()
                    living = command == legacy['command']
                    for job in legacy['jobs']:
                        public = R.job_folder(Path(legacy['root']), job) / 'result.json'
                        previous = R.saved_job(Path(legacy['root']), job) if public.exists() else None
                        if previous is not None and key(job) not in selected and not operational_interruption(previous) and not infrastructure_failure(previous, legacy['root']):
                            selected[key(job)] = previous
                            origins[key(job)] = str(R.job_folder(Path(legacy['root']), job) / 'result.json')
                        if living and previous is None and key(job) not in selected:
                            excluded_live.add(key(job))
                pending = select_pending(plan['jobs'], selected, control['priority_metrics'])
                available = [j for j in pending if key(j) not in task_ids and key(j) not in excluded_live]
                capacity = max(0, control['workers'] - len(excluded_live))
                ready = dependencies_ready(pool, plan)
                dependency_paused = not ready
                if dependency_paused:
                    save(revision / 'dependency_pause.json', {'time': now(), 'action': 'No new dispatch until models and embedding recover; transient readiness failure is not terminal.'})
                while ready and not stopped.is_set() and len(inflight) < capacity and available:
                    job = available.pop(0)
                    task_ids.add(key(job))
                    future = executor.submit(R.run_job, revision, job, plan, rows[job['case_id']], pool)
                    inflight[future] = job
                if not inflight:
                    if stopped.is_set() or not pending:
                        break
                    if excluded_live or dependency_paused:
                        publish()
                        stopped.wait(3)
                        continue
                    raise RuntimeError('Pending jobs exist but no eligible dispatch')
                done, _ = wait(inflight, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    job = inflight.pop(future)
                    result = future.result()
                    if infrastructure_failure(result, revision):
                        dependency_failure = True
                        stopped.set()
                        save(revision / 'dependency_failure.json', {'time': now(), 'job': job, 'action': 'Dispatch stopped; failed raw attempt preserved and excluded from completed count.'})
                    else:
                        selected[key(job)] = result
                        origins[key(job)] = str(R.job_folder(revision, job) / 'result.json')
                    task_ids.remove(key(job))
                    print(json.dumps({'event': 'completed', **job, 'stop': result['stop'], 'prediction': result.get('prediction'),
                                      'time': now()}, ensure_ascii=False), flush=True)
                publish()
        state = publish()
        state['status'] = 'blocked_infrastructure' if dependency_failure else 'completed' if state['completed'] == state['expected'] else 'stopped'
        save(revision / 'progress.json', state)
        return 0 if state['status'] == 'completed' else 2
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        save(revision / 'worker_error.json', {'time': now(), 'error': failure})
        raise
    finally:
        pool.stop_health_monitor()
        save(revision / 'pool_final.json', pool.snapshot())
        save(revision / 'exit_state.json', {'time': now(), 'error': failure})


def restore_if_idle(revision):
    setup = read(revision / 'revision.json')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        for port in (7860, 7862):
            for route in ('sessions', 'search/runs', 'medthink/runs', 'tool-tests'):
                with opener.open(f'http://127.0.0.1:{port}/api/{route}', timeout=5) as stream:
                    value = json.load(stream)
                if value.get('active') or any(r.get('status') in {'running', 'preparing', 'cancelling', 'finishing'}
                    for name in ('runs', 'sessions') for r in value.get(name, [])):
                    return {'status': 'skipped_actual_ui', 'port': port, 'route': route}
        from ama.web_gpu import handoff
        from ama.web_replicas import actual_batch_hosts
        hosts = {r['host'] for r in read(revision / 'plan.json')['web_pool']['replicas']}
        blocked = actual_batch_hosts(subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines(), hosts)
        return {'status': 'checked', 'blocked': sorted(blocked),
                'hosts': {h: handoff(Path(setup['runtime_repo']), 'restore', host=h) for h in sorted(hosts - blocked)}}
    except Exception as exc:
        return {'status': 'skipped_uncertain', 'error': f'{type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--revision', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--supervise', action='store_true')
    args = parser.parse_args()
    revision = args.revision.resolve()
    if args.execute:
        return execute(revision)
    if not args.supervise:
        parser.error('--execute or --supervise required')
    with (revision / 'runner.log').open('ab', buffering=0) as log:
        worker = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--revision', str(revision), '--execute'],
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        save(revision / 'launch_worker.json', {'worker_pid': worker.pid, 'started_at': now()})
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda signum, _: worker.send_signal(signum) if worker.poll() is None else None)
        code = worker.wait()
    save(revision / 'exit.json', {'code': code, 'finished_at': now()})
    repo = Path(read(revision / 'revision.json')['runtime_repo'])
    sys.path.insert(0, str(repo / 'src'))
    save(revision / 'gpu_restoration.json', restore_if_idle(revision))
    return code


if __name__ == '__main__':
    sys.exit(main())
