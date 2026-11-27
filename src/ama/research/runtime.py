"""Restricted Docker deployment using the unmodified SWE-ReX RemoteRuntime.

Only fixed, redirected command invocations cross RPC. File access is host-side,
fd-relative and bounded. A persistent ReX session owns a persistent workspace;
each user script has its own process session (cwd/env changes are script-local).
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import importlib.metadata
import hashlib
import json
import os
import shlex
import stat
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

from .files import RESPONSE_LIMIT, SOURCE_LIMIT, json_bytes, read_bytes, write_bytes, bounded_text
from .rootless_files import RootlessFiles
from .rootless_rpc import RootlessRPC, daemon_pid


class LoopBridge:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True, name='ama-rex-loop')
        self.thread.start()

    def call(self, coroutine, timeout):
        future = asyncio.run_coroutine_threadsafe(coroutine, self.loop)
        try:
            return future.result(timeout=timeout)
        except BaseException:
            future.cancel()
            raise

    def close(self):
        async def cancel():
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        try:
            self.call(cancel(), 2)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=2)
            if not self.thread.is_alive():
                self.loop.close()


def docker(*args, timeout=20, check=True):
    result = subprocess.run(['docker', *args], capture_output=True, text=True, timeout=timeout)
    if check and result.returncode:
        # Never emit container environment/auth arguments or unbounded logs.
        raise RuntimeError('Docker ' + args[0] + ' failed: ' + result.stderr[-1000:])
    return result


def engine_identity(timeout=20):
    value = json.loads(docker('info', '--format', '{{json .}}', timeout=timeout).stdout)
    identity = {key: value.get(key) for key in ('ID', 'ServerVersion', 'Architecture', 'KernelVersion', 'Name')}
    if daemon_pid() is not None:
        if 'name=rootless' not in (value.get('SecurityOptions') or []):
            raise ValueError('namespaced controller RPC requires a Rootless Docker engine')
        identity['rpc_transport'] = 'rootless_network_namespace'
    return identity


def policy_identity():
    package = Path(__file__).parent
    files = [*sorted(package.glob('*.py')), *sorted((package.parent / 'evidence').glob('*.py')),
             *(package.parent / n for n in ('agent.py', 'runner.py', 'model.py', 'responses_model.py'))]
    sources = {str(p.relative_to(package.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return hashlib.sha256(json_bytes(sources)).hexdigest()


def preflight(config):
    """Fail closed for private inputs before any model request or container mount."""
    if config.data_class != 'private':
        return
    image = json.loads(docker('image', 'inspect', config.image).stdout)[0]['Id']
    receipt = json.loads(config.isolation_receipt.read_text())
    required = {'host_gateway', 'nas', 'dgx', 'other_case', 'external', 'proxy', 'seal', 'oom', 'timeout'}
    if (receipt.get('schema') != 'ama-research-isolation-v1' or receipt.get('policy_sha256') != policy_identity() or receipt.get('image_id') != image
            or receipt.get('engine') != engine_identity()
            or not 0 <= time.time() - receipt.get('created_at', 0) < 86400
            or not all(receipt.get('checks', {}).get(k) is True for k in required)):
        raise ValueError('private data isolation receipt missing, stale, mismatched, or incomplete')


class DockerRuntime:
    def __init__(self, config, root: Path, deadline, event):
        self.config, self.root, self.deadline, self.event = config, root, deadline, event
        self.work = root / 'work'
        self.work.mkdir(mode=0o700)
        self.input = root / 'input'
        self.audit = root / 'audit'
        self.audit.mkdir(mode=0o700)
        self.name = 'ama-research-' + uuid4().hex[:16]
        self.network = self.name + '-net'
        self.firewall_name = self.name + '-firewall'
        self.bridge = None
        self.rootless_rpc = None
        self.rootless_files = None
        self.remote = None
        self.closed = False
        self.started = False
        self.network_created = False
        self.run_attempted = False
        self.paused = False
        self.commands = 0
        self.abort_reason = None
        self.abort_kind = None
        self.stop_monitor = threading.Event()
        self.monitor = None
        self.peak_workspace_bytes = 0
        self.on_progress = None
        self.display_secrets = []

    def _progress(self, kind, payload):
        if self.on_progress is not None:
            try:
                self.on_progress(kind, payload)
            except Exception:
                self.on_progress = None

    def _time(self, max_seconds=20, cleanup=False):
        return min(max_seconds, self.deadline.remaining(cleanup=cleanup))

    def start(self):
        if importlib.metadata.version('swe-rex') != '1.4.0':
            raise ValueError('research requires swe-rex==1.4.0')
        from swerex.runtime.remote import RemoteRuntime
        from swerex.runtime.abstract import CreateBashSessionRequest
        if os.getuid() == 0:
            raise ValueError('research requires a nonroot host account for private bind mounts')
        info = json.loads(docker('image', 'inspect', self.config.image, timeout=self._time()).stdout)[0]
        self.image_id = info['Id']
        self.engine = engine_identity(timeout=self._time())
        if self.config.data_class == 'private':
            receipt = json.loads(self.config.isolation_receipt.read_text())
            required = {'host_gateway', 'nas', 'dgx', 'other_case', 'external', 'proxy', 'seal', 'oom', 'timeout'}
            if (receipt.get('schema') != 'ama-research-isolation-v1' or receipt.get('policy_sha256') != policy_identity() or receipt.get('image_id') != self.image_id
                    or receipt.get('engine') != self.engine or not 0 <= time.time() - receipt.get('created_at', 0) < 86400
                    or not all(receipt.get('checks', {}).get(k) is True for k in required)):
                raise ValueError('private data isolation receipt missing, stale, mismatched, or incomplete')
        self.event('runtime_identity', image_id=self.image_id, engine=self.engine,
                   swe_rex='1.4.0', aiohttp=importlib.metadata.version('aiohttp'),
                   workspace_limit_kind='monitored_admission_not_hard_quota')
        token = uuid4().hex + uuid4().hex
        self.display_secrets.append(token)
        try:
            rootless_pid = daemon_pid()
            if rootless_pid is not None:
                self.rootless_files = RootlessFiles(rootless_pid, os.getuid())
                self.rootless_files.input(self.input)
                for path in self.input.rglob('*'):
                    self.rootless_files.input(path)
                self.rootless_files.workspace(self.work)
            self.network_created = True
            docker('network', 'create', '--internal', self.network, timeout=self._time())
            args = ['run', '-d', '--name', self.name, '--network', self.network,
                    '--user', f'{os.getuid()}:{os.getgid()}', '--read-only', '--cap-drop', 'ALL',
                    '--security-opt', 'no-new-privileges', '--pids-limit', '128',
                    '--memory', f'{self.config.memory_mib}m', '--memory-swap', f'{self.config.memory_mib}m',
                    '--cpus', str(self.config.cpus), '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=128m,mode=1777',
                    '--mount', f'type=bind,src={self.input},dst=/input,readonly',
                    '--mount', f'type=bind,src={self.work},dst=/work', '--workdir', '/work',
                    '--log-driver', 'local', '--log-opt', 'max-size=5m', '--log-opt', 'max-file=2',
                    '--env', 'HOME=/work', '--env', 'PYTHONDONTWRITEBYTECODE=1']
            for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
                        'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'):
                args += ['--env', key + '=']
            args += [self.image_id, 'swerex-remote', '--host', '0.0.0.0', '--port', '8000', '--auth-token', token]
            self.run_attempted = True
            docker(*args, timeout=self._time())
            self.started = True
            # Setup-only helper: shares network namespace, no data/socket/keys,
            # NET_ADMIN only. Its rules survive helper exit; the workload has no
            # capability to change them. Block all initiated traffic, including
            # Docker's loopback DNS, and allow replies to host-initiated RPC.
            rules = ('iptables -w 2 -P OUTPUT DROP; '
                     'iptables -w 2 -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT; '
                     'ip6tables -w 2 -P OUTPUT DROP; '
                     'ip6tables -w 2 -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT; '
                     'iptables-save; ip6tables-save')
            firewall = docker('run', '--rm', '--name', self.firewall_name, '--network', 'container:' + self.name,
                   '--user', '0:0', '--read-only', '--cap-drop', 'ALL', '--cap-add', 'NET_ADMIN',
                   '--security-opt', 'no-new-privileges', '--pids-limit', '16', '--memory', '64m',
                   self.image_id, 'sh', '-ec', rules, timeout=self._time())
            self.event('network_policy', mechanism='internal_network_and_namespace_output_firewall',
                       rules=firewall.stdout[:8192], helper_image_id=self.image_id, policy_sha256=policy_identity())
            network = json.loads(docker('inspect', '--format', '{{json .NetworkSettings.Networks}}',
                                        self.name, timeout=self._time()).stdout)[self.network]
            self.ip = network['IPAddress']
            if not self.ip:
                raise RuntimeError('no direct container IP; published ports are not allowed')
            host, port = self.ip, 8000
            if rootless_pid is not None:
                self.rootless_rpc = RootlessRPC(rootless_pid, self.ip)
                host, port = '127.0.0.1', self.rootless_rpc.port
            self.bridge = LoopBridge()
            self.remote = RemoteRuntime(host='http://' + host, port=port, auth_token=token, timeout=1)
            self.bridge.call(self.remote.wait_until_alive(timeout=self._time(20)), self._time(22))
            self.bridge.call(self.remote.create_session(CreateBashSessionRequest(session='case')), self._time())
            self.monitor = threading.Thread(target=self._monitor, daemon=True, name='ama-work-monitor')
            self.monitor.start()
        except BaseException:
            self.close()
            raise

    def _workspace_size(self):
        total = entries = 0
        for base, dirs, files in os.walk(self.work, followlinks=False):
            entries += len(dirs) + len(files)
            if entries > 10000:
                raise ValueError('workspace entry limit exceeded')
            for name in files:
                try:
                    info = os.lstat(Path(base) / name)
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
        self.peak_workspace_bytes = max(self.peak_workspace_bytes, total)
        if total > self.config.workspace_mib * 1024 * 1024:
            raise ValueError('workspace monitored byte limit exceeded')
        return total

    def _monitor(self):
        while not self.stop_monitor.wait(.25):
            try:
                self.deadline.remaining()
                self._workspace_size()
            except Exception as exc:
                self.abort_reason = str(exc)
                self.abort_kind = 'deadline' if isinstance(exc, TimeoutError) else 'resource_limit' if isinstance(exc, ValueError) else 'unknown'
                docker('kill', self.name, timeout=5, check=False)
                return

    def _active(self):
        if self.closed or self.paused or self.abort_reason:
            raise RuntimeError(self.abort_reason or 'workspace is not active')
        self.deadline.remaining()
        self._workspace_size()

    def read(self, path, offset=0, limit=RESPONSE_LIMIT):
        self._active()
        if type(limit) is not int or not 1 <= limit <= RESPONSE_LIMIT:
            raise ValueError('read response limit must be 1..65536 bytes')
        if path.startswith('/input/'):
            root, name = self.input, path[len('/input/'):]
        else:
            root, name = self.work, path.removeprefix('/work/')
        raw, size = read_bytes(root, name, limit=limit, offset=offset)
        text = bounded_text(raw)
        return {'text': text, 'bytes_read': len(raw), 'size': size,
                'offset': offset, 'truncated': offset + len(raw) < size or text != raw.decode('utf-8', errors='replace')}

    def write(self, path, text):
        self._active()
        if not isinstance(text, str):
            raise ValueError('file content must be text')
        name = path.removeprefix('/work/')
        data = text.encode()
        write_bytes(self.work, name, data, access=self.rootless_files.workspace if self.rootless_files else None)
        # Host audit is not mounted in the sandbox; preserve every tool write.
        index = len(list(self.audit.glob('write-*.json')))
        write_bytes(self.audit, f'write-{index:04d}.json', json_bytes({'path': name, 'text': text}))
        self._workspace_size()
        return {'path': '/work/' + name, 'bytes': len(data)}

    def execute_python(self, program, arguments):
        return self._execute_frozen(program, arguments, '.py', ['python3', '-I'], 'tracked_python')

    def execute_r(self, program, arguments):
        return self._execute_frozen(program, arguments, '.R', ['Rscript', '--vanilla'], 'tracked_r')

    def _execute_frozen(self, program, arguments, extension, interpreter, mode):
        """Execute frozen code and collect bounded stdout and stderr over the engine."""
        import selectors

        self._active()
        if self.commands >= self.config.exec_calls:
            raise ValueError('research execution budget exhausted')
        self.commands += 1
        script = f'.ama-grounding/program-{self.commands:04d}{extension}'
        write_bytes(self.input, script, program, limit=RESPONSE_LIMIT,
                    access=self.rootless_files.input if self.rootless_files else None)
        command = [*interpreter, '/input/' + script, *arguments]
        until = time.monotonic() + self._time(self.config.command_seconds)
        output = {'stdout': bytearray(), 'stderr': bytearray()}

        def remaining():
            seconds = until - time.monotonic()
            if seconds <= 0:
                raise TimeoutError('tracked execution timed out')
            return seconds

        with subprocess.Popen(['docker', 'exec', self.name, *command],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                with selectors.DefaultSelector() as mux:
                    for stream, name in ((process.stdout, 'stdout'), (process.stderr, 'stderr')):
                        mux.register(stream, selectors.EVENT_READ, name)
                    while mux.get_map():
                        for key, _ in mux.select(remaining()):
                            data = os.read(key.fd, 8192)
                            if data:
                                output[key.data].extend(data)
                                if len(output[key.data]) > RESPONSE_LIMIT:
                                    raise ValueError('tracked execution output exceeds byte limit')
                            else:
                                mux.unregister(key.fileobj)
                result = process.wait(timeout=remaining())
            except BaseException:
                process.kill()
                self.abort_reason = 'tracked execution failed or ambiguous'
                self.abort_kind = 'tracked_execution_error'
                self.close()
                raise
        self._active()
        self.event('sandbox_exec', command_number=self.commands, exit_code=result,
                   mode=mode, output_bytes=len(output['stdout']))
        return {'exit_code': result, 'command': command, 'stdout': bytes(output['stdout']),
                'stderr': bytes(output['stderr']), 'image_id': self.image_id}

    def execute(self, command):
        self._active()
        if not isinstance(command, str) or not command.strip() or len(command.encode()) > RESPONSE_LIMIT:
            raise ValueError('command must contain 1..65536 bytes')
        if self.commands >= self.config.exec_calls:
            raise ValueError('research execution budget exhausted')
        from swerex.runtime.abstract import BashAction, BashInterruptAction
        self.commands += 1
        number = f'{self.commands:04d}'
        script = '.ama/command-' + number + '.sh'
        log = '.ama/log-' + number + '.txt'
        raw = command.encode() + b'\n'
        write_bytes(self.work, script, raw, access=self.rootless_files.workspace if self.rootless_files else None)
        write_bytes(self.audit, 'command-' + number + '.sh', raw)
        # setsid removes the controlling terminal; output does not enter ReX JSON.
        wrapped = (f'setsid --wait bash --noprofile --norc {shlex.quote("/work/" + script)} '
                   f'</dev/null >{shlex.quote("/work/" + log)} 2>&1')
        started = time.monotonic()
        archived_log = None
        phase = 'execution'
        try:
            seconds = self._time(self.config.command_seconds)
            self._progress('command_start', {'number': self.commands, 'execution_limit': self.config.exec_calls, 'code': command,
                           'path': '/work/' + script, 'audit': str(self.audit / ('command-' + number + '.sh'))})
            observation = self.bridge.call(self.remote.run_in_session(BashAction(
                session='case', command=wrapped, timeout=seconds, check='silent')), self._time(seconds + 2, cleanup=True))
            if observation.exit_code is None:
                raise RuntimeError('missing command exit code; execution outcome ambiguous')
            self._active()
            self.resources()
            data, size = read_bytes(self.work, log, source_limit=self.config.workspace_mib * 1024 * 1024,
                                    limit=RESPONSE_LIMIT)
            phase = 'archive'
            self._archive_log(log, number)
            phase = 'complete'
            archived_log = str(self.audit / ('log-' + number + '.txt'))
            result = {'exit_code': observation.exit_code, 'output': bounded_text(data),
                      'output_bytes': size, 'truncated': size > len(data) or bounded_text(data) != data.decode('utf-8', errors='replace'), 'log': 'audit/log-' + number + '.txt'}
            self.event('sandbox_exec', command_number=self.commands, exit_code=observation.exit_code,
                       duration_ms=int((time.monotonic() - started) * 1000), output_bytes=size)
            self._progress('command_result', {'number': self.commands, 'execution_limit': self.config.exec_calls, 'exit_code': observation.exit_code,
                           'output': result['output'], 'output_bytes': size, 'output_truncated': result['truncated'],
                           'log': archived_log, 'audit': str(self.audit / ('command-' + number + '.sh'))})
            return result
        except BaseException as exc:
            self.event('sandbox_exec_error', command_number=self.commands, category=type(exc).__name__)
            # Interrupt is best-effort, followed by independent process-group audit
            # and whole-container teardown. Never replay an ambiguous command.
            try:
                self.bridge.call(self.remote.run_in_session(BashInterruptAction(session='case')), 2)
            except BaseException:
                pass
            try:
                audit = docker('top', self.name, '-eo', 'pid,ppid,pgid,sid,stat,comm', timeout=3, check=False)
                write_bytes(self.audit, 'processes-on-error.txt', audit.stdout.encode()[:RESPONSE_LIMIT])
                self._archive_log(log, number)
                archived_log = str(self.audit / ('log-' + number + '.txt'))
            except Exception:
                pass
            if isinstance(exc, KeyboardInterrupt):
                self.abort_kind = 'cancelled'
            elif self.abort_kind is None:
                self.abort_kind = ('deadline' if time.monotonic() >= self.deadline.end - self.deadline.reserve else
                                   'timeout' if isinstance(exc, TimeoutError) else
                                   'archive_failed' if phase == 'archive' else 'unknown')
            self._progress('command_error', {'number': self.commands, 'execution_limit': self.config.exec_calls, 'category': type(exc).__name__,
                           'outcome': self.abort_kind,
                           'log': archived_log, 'audit': str(self.audit / ('command-' + number + '.sh'))})
            self.abort_reason = 'command failed or ambiguous: ' + type(exc).__name__
            self.close()
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise RuntimeError(self.abort_reason) from exc

    def _archive_log(self, name, number):
        # Stream in bounded chunks, preserve logs independently of model responses.
        offset = 0
        with (self.audit / ('log-' + number + '.txt')).open('wb') as out:
            while True:
                data, size = read_bytes(self.work, name, source_limit=self.config.workspace_mib * 1024 * 1024,
                                        limit=RESPONSE_LIMIT, offset=offset)
                out.write(data)
                offset += len(data)
                if not data or offset >= size:
                    break
                self.deadline.remaining(cleanup=True)

    def resources(self):
        if not self.started or self.paused:
            return
        result = docker('exec', self.name, 'sh', '-c',
                        'for f in memory.peak memory.events cpu.stat; do echo "$f"; cat "/sys/fs/cgroup/$f"; done',
                        timeout=self._time(3, cleanup=True), check=False)
        if result.returncode == 0:
            self.event('cgroup_resources', measurements=result.stdout[:8192])

    def pause(self):
        self._active()
        self.resources()
        docker('pause', self.name, timeout=self._time())
        self.paused = True

    def resume(self):
        if not self.paused or self.closed:
            raise RuntimeError('workspace cannot resume')
        docker('unpause', self.name, timeout=self._time())
        self.paused = False

    def _cleanup_time(self, cap):
        # A missed deadline must never suppress kill/rm. Emergency cleanup is
        # bounded and reported, rather than pretending the deadline was met.
        remaining = self.deadline.end - time.monotonic()
        if remaining < 2:
            self.event('deadline_overrun_cleanup', overrun_seconds=max(0, -remaining))
        return min(cap, max(2, remaining))

    def close(self):
        if self.closed:
            return
        self.stop_monitor.set()
        errors = []
        try:
            if self.run_attempted:
                # Optional audit never prevents mandatory teardown.
                try:
                    if self.deadline.remaining(cleanup=True) > 4:
                        self.resources()
                        log = docker('logs', '--tail', '100', self.name, timeout=self._time(2, cleanup=True), check=False)
                        write_bytes(self.audit, 'runtime.log', (log.stdout + log.stderr).encode()[:RESPONSE_LIMIT])
                        state = docker('inspect', '--format', '{{json .State}}', self.name,
                                       timeout=self._time(2, cleanup=True), check=False)
                        if state.returncode == 0:
                            self.event('container_final_state', state=json.loads(state.stdout))
                except Exception as exc:
                    self.event('cleanup_audit_unavailable', category=type(exc).__name__)
                for name in (self.firewall_name, self.name):
                    try:
                        result = docker('rm', '-f', name, timeout=self._cleanup_time(10), check=False)
                        if result.returncode != 0 and 'No such container' not in result.stderr:
                            errors.append('container teardown failed: ' + name)
                    except Exception as exc:
                        errors.append('container teardown uncertain: ' + type(exc).__name__)
                self.started = False
            if self.network_created:
                try:
                    result = docker('network', 'rm', self.network, timeout=self._cleanup_time(5), check=False)
                    if result.returncode != 0 and 'not found' not in result.stderr:
                        errors.append('network teardown failed')
                    else:
                        self.network_created = False
                except Exception as exc:
                    errors.append('network teardown uncertain: ' + type(exc).__name__)
        finally:
            if self.monitor and self.monitor is not threading.current_thread():
                self.monitor.join(timeout=1)
            if self.bridge:
                self.bridge.close()
                self.bridge = None
            if self.rootless_rpc:
                self.rootless_rpc.close()
                self.rootless_rpc = None
        if errors:
            self.abort_kind = 'cleanup_failed'
            self.abort_reason = '; '.join(errors)
            self.event('cleanup_failed', errors=errors)
            raise RuntimeError(self.abort_reason + '; no evidence may be released')
        self.closed = True
        self.event('runtime_closed', peak_workspace_bytes=self.peak_workspace_bytes,
                   commands=self.commands, abort_reason=self.abort_reason)
