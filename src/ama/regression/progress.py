"""Best-effort aggregate CI telemetry; never an acceptance or scoring input.

Only the trusted host formats GitHub text. Container progress is untrusted,
size-bounded numeric data; detailed records and arbitrary strings never pass.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import threading
import time
import urllib.request

TASKS = ('mimic-cdm', 'mimic-cxr', 'pathvqa')
STAGES = ('preflight', 'build', 'candidate', 'inference', 'scoring', 'cleanup', 'finished')
FIELDS = ('started', 'finished', 'completed', 'active', 'execution_failed', 'interrupted', 'parsed_decisions')
LIMIT = 8192


def read_snapshot(runs, episodes, turns):
    """No recursive search, symlinks, FIFO opens, or clinical record parsing."""
    root = Path(runs)
    for parent in (root, *root.parents):
        if parent.is_symlink():
            return None
    raw = None
    directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
    root_fd = os.open(root, directory_flags)
    try:
        with os.scandir(root_fd) as entries:
            for index, entry in enumerate(entries):
                if index >= 64:
                    return None
                if not entry.is_dir(follow_symlinks=False):
                    continue
                child_fd = os.open(entry.name, directory_flags, dir_fd=root_fd)
                try:
                    try:
                        fd = os.open('progress.json', os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=child_fd)
                    except FileNotFoundError:
                        continue
                    with os.fdopen(fd, 'rb') as stream:
                        info = os.fstat(stream.fileno())
                        if not stat.S_ISREG(info.st_mode) or info.st_size > LIMIT or raw is not None:
                            return None
                        raw = stream.read(LIMIT + 1)
                finally:
                    os.close(child_fd)
    finally:
        os.close(root_fd)
    if raw is None:
        return None
    if len(raw) > LIMIT:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get('schema') != 'ama-run-progress-v1':
        return None
    if (type(value.get('total')) is not int or type(value.get('total_turns')) is not int
            or value['total'] != episodes or value['total_turns'] != turns):
        return None
    result = {}
    for field in FIELDS:
        count = value.get(field)
        bound = turns if field == 'parsed_decisions' else episodes
        if type(count) is not int or not 0 <= count <= bound:
            return None
        result[field] = count
    if (result['active'] + result['finished'] != result['started']
            or result['completed'] > result['finished']
            or result['execution_failed'] > result['finished']
            or result['interrupted'] > result['finished']):
        return None
    return result


def summary(snapshot):
    lines = [f"Stage: {snapshot['stage']} | benchmark: {snapshot['benchmark'] or 'all'} | elapsed: {snapshot['elapsed_seconds']}s",
             '', '| Benchmark | Fully processed | Running | Execution failures | Interrupted | Parsed Decisions |',
             '|---|---:|---:|---:|---:|---:|']
    for row in snapshot['benchmarks']:
        if row['counts_available']:
            cells = (f"{row['completed']}/{row['total']}", row['active'], row['execution_failed'],
                     row['interrupted'], f"{row['parsed_decisions']}/{row['total_turns']}")
        else:
            cells = ('unavailable', '—', '—', '—', '—')
        lines.append('| ' + row['benchmark'] + ' | ' + ' | '.join(map(str, cells)) + ' |')
    lines.extend(['', f"Last progress change: {snapshot['last_progress_seconds']}s ago.",
        'Fully processed counts episodes whose stages were attempted, including invalid model outputs; '
        'parsed Decisions are not acceptance or medical scores. Cancelled/unstarted stages are not complete.',
        'Live telemetry only; final evaluation status and performance are reported after scoring and cleanup.'])
    return '\n'.join(lines)


class GitHubCheck:
    def __init__(self, repository, check_id, token, *, opener=urllib.request.urlopen):
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository) or not str(check_id).isdigit() or not token:
            raise ValueError('invalid progress destination')
        self.url = f'https://api.github.com/repos/{repository}/check-runs/{check_id}'
        self.token, self.opener = token, opener

    def __call__(self, snapshot, stopped):
        headers = {'Authorization': 'Bearer ' + self.token, 'Accept': 'application/vnd.github+json',
                   'X-GitHub-Api-Version': '2022-11-28', 'Content-Type': 'application/json'}
        with self.opener(urllib.request.Request(self.url, headers=headers), timeout=5) as response:
            existing = json.loads(response.read(65536))
        if existing.get('status') == 'completed' or stopped.is_set():
            return
        payload = {'output': {'title': 'Regression progress: ' + snapshot['stage'], 'summary': summary(snapshot)}}
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers=headers, method='PATCH')
        with self.opener(request, timeout=5) as response:
            response.read(65536)


class ProcessCheck:
    """One bounded HTTP child per tick; cancellation can terminate DNS/connect too."""
    def __init__(self, repository, check_id, token):
        GitHubCheck(repository, check_id, token)  # Validate destination before any process.
        self.repository, self.check_id, self.token = repository, str(check_id), token
        self.lock, self.process, self.closed = threading.Lock(), None, False

    def __call__(self, snapshot, stopped):
        with self.lock:
            if self.closed or stopped.is_set():
                return
            env = {key: value for key, value in os.environ.items() if key in {
                'PATH', 'PYTHONPATH', 'HTTP_PROXY', 'HTTPS_PROXY', 'NO_PROXY',
                'http_proxy', 'https_proxy', 'no_proxy', 'SSL_CERT_FILE', 'SSL_CERT_DIR'}}
            env['AMA_PROGRESS_GITHUB_TOKEN'] = self.token
            process = self.process = subprocess.Popen(
                [sys.executable, '-m', 'ama.regression.progress', '--publish'],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True, env=env)
        try:
            process.communicate(json.dumps({'repository': self.repository, 'check_id': self.check_id,
                                           'snapshot': snapshot}), timeout=12)
            if process.returncode and not stopped.is_set():
                raise RuntimeError('progress_update_failed')
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=2)
            with self.lock:
                self.process = None

    def close(self):
        with self.lock:
            self.closed = True
            if self.process is not None and self.process.poll() is None:
                try:
                    self.process.kill()
                except ProcessLookupError:
                    pass



class Progress:
    def __init__(self, directory, *, publish=None, stream=None, interval=60, clock=time.monotonic):
        if type(interval) not in (int, float) or not 30 <= interval <= 60:
            raise ValueError('progress interval must be 30 to 60 seconds')
        self.directory = Path(directory)
        self.publish, self.stream = publish, stream if stream is not None else sys.stdout
        self.interval, self.clock = interval, clock
        self.lock = threading.RLock()
        self.stopped = threading.Event()
        self.started = self.changed = clock()
        self.stage, self.benchmark, self.rows, self.locations = 'preflight', None, {}, {}
        self.last_sent = None
        self.thread = None
        self.last_signature = None
        self.publish_failures = 0

    def __enter__(self):
        self.thread = threading.Thread(target=self._loop, name='ama-ci-progress', daemon=True)
        try:
            self.thread.start()
        except RuntimeError:
            self.thread = None
        return self

    def __exit__(self, *_):
        self.stopped.set()
        if self.publish and hasattr(self.publish, 'close'):
            try:
                self.publish.close()
            except Exception:
                pass
        if self.thread:
            # Production transport terminates its child, including stuck DNS.
            # No publisher remains when the workflow writes its final check.
            self.thread.join(timeout=15)
        self.persist()

    def update(self, stage, *, benchmark=None, total=None, total_turns=None, runs=None):
        if stage not in STAGES or benchmark is not None and benchmark not in TASKS:
            return
        with self.lock:
            if self.stopped.is_set():
                return
            if stage != self.stage:
                self.changed = self.clock()
            self.stage, self.benchmark = stage, benchmark
            if benchmark is not None:
                row = self.rows.setdefault(benchmark, {'benchmark': benchmark, 'counts_available': False})
                if type(total) is int and total >= 0 and type(total_turns) is int and total_turns >= total:
                    row.update(total=total, total_turns=total_turns)
                if runs is not None:
                    self.locations[benchmark] = Path(runs)
            self._refresh()
            self.persist()
            # Fixed enumeration only; no model output or exception interpolated.
            try:
                self.stream.write('AMA progress: stage=' + stage + (' benchmark=' + benchmark if benchmark else '') + '\n')
                self.stream.flush()
            except Exception:
                pass

    def _refresh(self):
        for name, location in self.locations.items():
            row = self.rows[name]
            try:
                value = read_snapshot(location, row['total'], row['total_turns'])
            except (OSError, ValueError, KeyError, TypeError):
                value = None
            row['counts_available'] = value is not None
            if value is not None:
                row.update(value)
                if self.stage == 'finished' and value['active']:
                    row['counts_available'] = False  # Hard-killed worker snapshot is not a live count.
        signature = json.dumps([self.stage, self.benchmark, self.rows], sort_keys=True)
        if self.last_signature != signature:
            self.changed = self.clock()
            self.last_signature = signature

    def snapshot(self):
        with self.lock:
            self._refresh()
            return {'schema': 'ama-ci-progress-v1', 'stage': self.stage, 'benchmark': self.benchmark,
                    'elapsed_seconds': max(0, int(self.clock() - self.started)),
                    'last_progress_seconds': max(0, int(self.clock() - self.changed)),
                    'benchmarks': [dict(self.rows[n]) for n in TASKS if n in self.rows]}

    def persist(self):
        try:
            value = self.snapshot()
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary = self.directory / 'progress.json.tmp'
            temporary.write_text(json.dumps(value, indent=2) + '\n')
            temporary.chmod(0o600)
            temporary.replace(self.directory / 'progress.json')
        except Exception:
            pass  # Telemetry cannot change acceptance or stop inference.

    def tick(self):
        with self.lock:
            if self.stopped.is_set():
                return
            now = self.clock()
            if self.last_sent is not None and now - self.last_sent < self.interval:
                return
            self.last_sent = now
            value = self.snapshot()
            self.persist()
        try:
            self.stream.write(summary(value) + '\n')
            self.stream.flush()
        except Exception:
            pass
        if self.publish and not self.stopped.is_set():
            try:
                self.publish(value, self.stopped)
            except Exception:
                self.publish_failures += 1
                try:
                    self.stream.write('AMA progress: GitHub update unavailable; evaluation continues.\n')
                    self.stream.flush()
                except Exception:
                    pass

    def _loop(self):
        while not self.stopped.is_set():
            try:
                self.tick()
            except Exception:
                pass
            self.stopped.wait(self.interval)


def from_environment(directory, repository):
    publisher = None
    check_id, token = os.environ.get('AMA_PROGRESS_CHECK_ID'), os.environ.get('AMA_PROGRESS_GITHUB_TOKEN')
    if check_id and token:
        try:
            publisher = ProcessCheck(repository, check_id, token)
        except ValueError:
            pass
    return Progress(directory, publish=publisher)


if __name__ == '__main__':
    if sys.argv[1:] != ['--publish']:
        raise SystemExit(2)
    try:
        request = json.loads(sys.stdin.read(65536))
        GitHubCheck(request['repository'], request['check_id'], os.environ['AMA_PROGRESS_GITHUB_TOKEN'])(
            request['snapshot'], threading.Event())
    except Exception:
        raise SystemExit(1) from None
