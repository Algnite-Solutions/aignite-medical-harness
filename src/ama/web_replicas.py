"""One shared request pool and task-scoped GPU handoff for the local Web UI."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
import json
import subprocess
import shlex
from pathlib import Path
import threading
import time
import urllib.request
from urllib.parse import urlsplit

from .model import ModelError


def transient(error):
    return isinstance(error, ModelError) and (error.http_status in (408, 429, 500, 502, 503, 504)
                                              or 'model connection failed:' in str(error))


def actual_batch_hosts(commands, configured):
    """Conservatively scope frozen batch GPU ownership to its saved pool."""
    blocked=set()
    for command in commands:
        try:parts=shlex.split(command)
        except ValueError:continue
        runners=[p for p in parts if p.endswith('/runner.py') or p.endswith('/medthink_batch.py')]
        if '--execute' not in parts or not runners:continue
        hosts=None
        script=Path(runners[0])
        for parent in list(script.parents)[:6]:
            plan=parent/'plan.json'
            if not plan.is_file():continue
            try:
                data=json.loads(plan.read_text())
                found={r['host'] for r in data['web_pool']['replicas']}
                if found and found <= {'h20','l20x','a100','l20'}:hosts=found
            except (OSError,ValueError,KeyError,TypeError):pass
            break
        blocked.update(configured if hosts is None else hosts)
    return blocked


class WebReplicas:
    def __init__(self, repo, config):
        self.repo = repo
        self.rows = copy.deepcopy(config['replicas'])
        self.expected_model = config.get('model', 'Qwen3.5-9B')
        self.endpoints = [row['base_url'].rstrip('/') for row in self.rows]
        self.limit, self.per_endpoint = config.get('max_inflight', 32), config.get('per_endpoint', 4)
        if (not self.rows or len(set(self.endpoints)) != len(self.rows) or
                type(self.limit) is not int or not 1 <= self.limit <= 64 or
                type(self.per_endpoint) is not int or not 1 <= self.per_endpoint <= 16):
            raise ValueError('Invalid Web replica configuration')
        for row, endpoint in zip(self.rows, self.endpoints):
            url = urlsplit(endpoint)
            if row['host'] not in {'h20', 'l20x', 'a100', 'l20'} or url.scheme != 'http' or url.hostname != '127.0.0.1' or url.path != '/v1':
                raise ValueError('Web replicas require configured local AI Studio forwards')
        self.condition = threading.Condition()
        self.active, self.total = [0] * len(self.rows), [0] * len(self.rows)
        self.enabled, self.cooldown = [True] * len(self.rows), [0.] * len(self.rows)
        self.errors = [None] * len(self.rows)
        self.handoff_verified = [False] * len(self.rows)
        self.health_checked = [None] * len(self.rows)
        self.health_stop = threading.Event()
        self.health_thread = None
        self.cursor = 0
        self.resource_lock, self.task_lock = threading.RLock(), threading.Lock()
        self.tasks, self.prepared = set(), False
        self.preparation = None

    def snapshot(self):
        with self.condition:
            return {url: {'host': self.rows[i]['host'], 'active': self.active[i], 'requests': self.total[i],
                          'enabled': self.enabled[i], 'cooling_down': self.cooldown[i] > time.monotonic(),
                          'error': self.errors[i], 'health_checked_at': self.health_checked[i]}
                    for i, url in enumerate(self.endpoints)}

    @contextmanager
    def reserve(self, cancel=None):
        unavailable_since = None
        with self.condition:
            while True:
                if cancel is not None and cancel.is_set():
                    from block_search_v2 import RequestBudgetExceeded
                    raise RequestBudgetExceeded('Search stopped by user')
                ready = [i for i in range(len(self.rows)) if self.enabled[i] and
                         self.cooldown[i] <= time.monotonic() and self.active[i] < self.per_endpoint]
                if ready and sum(self.active) < self.limit:
                    index = min(ready, key=lambda i: (self.active[i], (i - self.cursor) % len(self.rows)))
                    self.cursor = (index + 1) % len(self.rows)
                    self.active[index] += 1
                    self.total[index] += 1
                    break
                if not any(self.enabled):
                    unavailable_since = unavailable_since or time.monotonic()
                    if not self.prepared or not any(self.handoff_verified) or time.monotonic() - unavailable_since >= 120:
                        raise ModelError('model connection failed: no healthy replica after bounded recovery wait')
                else:
                    unavailable_since = None
                self.condition.wait(.1)
        try:
            yield index
        finally:
            with self.condition:
                self.active[index] -= 1
                self.condition.notify_all()

    def failed(self, index, error):
        if transient(error):
            with self.condition:
                self.cooldown[index] = time.monotonic() + 10
                self.errors[index] = str(error)
                self.enabled[index] = False
                self.condition.notify_all()

    def succeeded(self, index):
        with self.condition:
            self.cooldown[index], self.errors[index] = 0., None

    def health(self, index):
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(self.endpoints[index] + '/models', timeout=3) as response:
                data = json.load(response)
            return any(row['id'] == self.expected_model for row in data['data'])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def refresh_health(self):
        """Probe readiness, never generation; only rejoin hosts already handed off."""
        with self.condition:
            indices = [i for i in range(len(self.rows)) if self.handoff_verified[i]
                       and self.cooldown[i] <= time.monotonic()]
        if not indices:
            return
        with ThreadPoolExecutor(max_workers=len(indices)) as executor:
            values = list(executor.map(self.health, indices))
        with self.condition:
            for index, healthy in zip(indices, values):
                self.health_checked[index] = time.time()
                # A transport error during this health request still owns its cooldown.
                if self.cooldown[index] > time.monotonic():
                    continue
                self.enabled[index] = healthy
                self.errors[index] = None if healthy else 'Model readiness check failed; excluded until healthy'
            self.condition.notify_all()

    def start_health_monitor(self):
        self.health_stop.clear()
        def monitor():
            while not self.health_stop.wait(10):
                self.refresh_health()
        self.health_thread = threading.Thread(target=monitor, daemon=True, name='model-pool-health')
        self.health_thread.start()

    def stop_health_monitor(self):
        self.health_stop.set()
        if self.health_thread and self.health_thread is not threading.current_thread():
            self.health_thread.join(timeout=5)
        self.health_thread = None

    def begin(self, task):
        from .web_gpu import handoff
        with self.task_lock:
            self.tasks.add(task)
        try:
            with self.resource_lock:
                if self.prepared:
                    return {'status': 'ready_shared', 'hosts': self.preparation['hosts']}
                hosts = list(dict.fromkeys(row['host'] for row in self.rows))
                with ThreadPoolExecutor(max_workers=len(hosts)) as executor:
                    values = list(executor.map(lambda host: handoff(self.repo, 'release', host=host), hosts))
                release = dict(zip(hosts, values))
                with ThreadPoolExecutor(max_workers=len(self.rows)) as executor:
                    healthy = list(executor.map(self.health, range(len(self.rows))))
                with self.condition:
                    self.handoff_verified = [release[row['host']]['status'] in {
                        'occupancy_stopped', 'occupancy_not_running'} for row in self.rows]
                    self.enabled = [healthy[i] and self.handoff_verified[i] for i in range(len(self.rows))]
                    self.health_checked = [time.time()] * len(self.rows)
                    self.cooldown = [0.] * len(self.rows)
                    self.errors = [None if enabled else 'GPU handoff or service readiness failed'
                                   for enabled in self.enabled]
                self.preparation = {'status': 'ready' if any(self.enabled) else 'failed',
                                    'hosts': release, 'replicas': self.snapshot()}
                self.prepared = True
                if not any(self.enabled):
                    raise ModelError('Cannot prepare either GPU host; no inference requests were sent')
                self.start_health_monitor()
                return copy.deepcopy(self.preparation)
        except Exception:
            self.end(task)
            raise

    def end(self, task):
        from .web_gpu import handoff
        with self.resource_lock:
            with self.task_lock:
                self.tasks.discard(task)
                if self.tasks:
                    return {'status': 'skipped_actual_task', 'active_tasks': len(self.tasks)}
            if not self.prepared:
                return {'status': 'not_prepared'}
            self.stop_health_monitor()
            try:
                commands = subprocess.check_output(['ps', '-axo', 'command='], text=True).splitlines()
                blocked=actual_batch_hosts(commands,set(self.preparation['hosts']))
                hosts = [host for host, result in self.preparation['hosts'].items()
                         if host not in blocked and result['status'] in {'occupancy_stopped', 'occupancy_not_running'}]
                if not hosts:
                    return {'status': 'skipped_actual_batch' if blocked else 'not_prepared'}
                with ThreadPoolExecutor(max_workers=len(hosts)) as executor:
                    values = list(executor.map(lambda host: handoff(self.repo, 'restore', host=host), hosts))
                return {'status': 'restoration_checked', 'hosts': dict(zip(hosts, values)), 'skipped_batch_hosts':sorted(blocked)}
            finally:
                self.prepared = False


class RoutedModel:
    """Web-only adapter; returned model outputs are never resampled."""
    def __init__(self, pool, factory, name, config, timeout):
        self.pool, self.factory = pool, factory
        self.name, self.config, self.timeout = name, copy.deepcopy(config), timeout
        self.on_request = None
        self.last_usage = self.last_finish_reason = None

    def complete(self, history, tools=None, *, tool_choice=None):
        self.last_usage = self.last_finish_reason = None
        for attempt in range(3):
            with self.pool.reserve() as index:
                config = dict(self.config, base_url=self.pool.endpoints[index])
                model = self.factory(self.name, config, self.timeout)
                model.on_request = (lambda request: self.on_request({**request, 'attempt': attempt + 1,
                                                                    'replica_index': index})) if self.on_request else None
                try:
                    options = {'tool_choice': tool_choice} if tool_choice is not None else {}
                    result = model.complete(history, tools=tools, **options)
                    self.pool.succeeded(index)
                    self.config = config
                    self.last_usage, self.last_finish_reason = model.last_usage, getattr(model, 'last_finish_reason', None)
                    return result
                except Exception as exc:
                    self.pool.failed(index, exc)
                    if not transient(exc) or attempt == 2:
                        raise
            time.sleep(2 ** attempt)
