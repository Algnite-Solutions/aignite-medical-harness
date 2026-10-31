"""Authenticated HTTP tools service over an already validated registration."""
from __future__ import annotations

from dataclasses import dataclass, field
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time

from .data import RegisteredData
from .protocol import (PROTOCOL, MAX_BODY, MAX_IMAGES, MEDIA, CallRequest, CallResponse,
                       EvidenceRequest, ImageContent, Info, RemoteError, SessionRequest,
                       canonical, parameter_validator, schema_digest, tool_specs)


@dataclass
class Session:
    backend: object
    directory: Path
    turns: list
    touched: float
    ordinal: int = -1
    calls: set = field(default_factory=set)


class ToolService:
    def __init__(self, data: RegisteredData, *, code_version, environment_id, token_env,
                 work_directory, ttl_seconds=600, max_sessions=128, clock=time.monotonic,
                 control_directory=None):
        if not code_version or not environment_id or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', token_env):
            raise RemoteError('service_config_invalid')
        self.token = os.environ.get(token_env)
        if not self.token or ttl_seconds <= 0 or max_sessions <= 0:
            raise RemoteError('service_config_invalid')
        self.data, self.clock = data, clock
        self.ttl_seconds, self.max_sessions = ttl_seconds, max_sessions
        self.work_directory = Path(work_directory)
        self.work_directory.mkdir(parents=True, exist_ok=True)
        self.sessions = {}
        self.lock = threading.RLock()
        self.closed = False
        self.cleanup_failures = 0
        self.control_directory = Path(control_directory) if control_directory else None
        self.info = Info(code_version=code_version, environment_id=environment_id,
                         tool_schema_sha256=schema_digest(data.specs), tools=data.specs,
                         data=data.identity(), image_tools=data.adapter.image_tools)
        self.validators = {s.name: parameter_validator(s.parameters) for s in data.specs}
        self._publish_control()

    def _maintenance(self):
        if self.control_directory is None:
            return None
        path = self.control_directory / 'maintenance.json'
        if not path.exists():
            return None
        try:
            value = json.loads(path.read_text())['nonce']
            if not isinstance(value, str) or not re.fullmatch('[a-f0-9]{32}', value):
                raise ValueError()
            return value
        except (OSError, ValueError, KeyError, TypeError):
            return 'invalid'  # Fail closed for admission; never acknowledge bad control.

    def _publish_control(self):
        if self.control_directory is not None:
            value = {'schema': 'ama-tools-control-v1', 'maintenance': self._maintenance(),
                     'active_sessions': len(self.sessions), 'closed': self.closed,
                     'cleanup_failures': self.cleanup_failures}
            temporary = self.control_directory / 'status.tmp'
            temporary.write_text(json.dumps(value))
            temporary.replace(self.control_directory / 'status.json')

    def authenticate(self, authorization):
        if not hmac.compare_digest(authorization or '', 'Bearer ' + self.token):
            raise RemoteError('unauthorized', 401)

    def reap(self):
        with self.lock:
            expired = [sid for sid, value in self.sessions.items() if self.clock() - value.touched >= self.ttl_seconds]
            for sid in expired:
                try:
                    self._delete(sid)
                except RemoteError:
                    pass  # retain failure count, but still reap the remaining sessions
            self._publish_control()
            return len(expired)

    def _delete(self, sid):
        value = self.sessions.pop(sid, None)
        if value:
            failed = False
            try:
                value.backend.close()
            except BaseException:
                failed = True
            finally:
                try:
                    shutil.rmtree(value.directory)
                except OSError:
                    failed = True
            if failed:
                self.cleanup_failures += 1
                raise RemoteError('session_cleanup_failed', 500)

    def close(self):
        with self.lock:
            self.closed = True
            for sid in list(self.sessions):
                try:
                    self._delete(sid)
                except RemoteError:
                    pass
            self._publish_control()
            return {'status': 'error' if self.cleanup_failures else 'ok',
                    'cleanup_failures': self.cleanup_failures}

    def _session(self, sid):
        if sid not in self.sessions:
            raise RemoteError('session_unknown', 404)
        value = self.sessions[sid]
        value.touched = self.clock()
        return value

    def dispatch(self, method, path, payload, *, authorization, protocol):
        self.authenticate(authorization)
        if protocol != PROTOCOL:
            raise RemoteError('protocol_mismatch', 409)
        with self.lock:
            self.reap()
            if self.closed:
                raise RemoteError('service_stopped', 503)
            if method == 'GET' and path == '/v1/info':
                return 200, {**self.info.model_dump(), 'cleanup_failures': self.cleanup_failures}
            if method == 'POST' and path == '/v1/sessions':
                if self._maintenance() is not None:
                    raise RemoteError('service_maintenance', 503)
                request = SessionRequest.model_validate(payload)
                if (request.data_version != self.info.data.version
                        or request.registration_sha256 != self.info.data.registration_sha256):
                    raise RemoteError('data_identity_mismatch', 409)
                if request.tool_schema_sha256 != self.info.tool_schema_sha256:
                    raise RemoteError('tool_schema_mismatch', 409)
                if request.session_id in self.sessions:
                    raise RemoteError('session_duplicate', 409)
                if len(self.sessions) >= self.max_sessions:
                    raise RemoteError('session_capacity', 503)
                turns = self.data.turns(request.episode_id)
                directory = Path(tempfile.mkdtemp(prefix='ama-session-', dir=self.work_directory))
                backend = None
                try:
                    backend = self.data.adapter.open(self.data, request.episode_id, directory)
                    if schema_digest(tool_specs(backend.tools)) != self.info.tool_schema_sha256:
                        raise RemoteError('tool_schema_mismatch', 409)
                    self.sessions[request.session_id] = Session(backend, directory, turns, self.clock())
                except BaseException:
                    if backend:
                        backend.close()
                    shutil.rmtree(directory)
                    raise
                self._publish_control()
                return 201, {'session_id': request.session_id, 'status': 'created'}
            match = re.fullmatch(r'/v1/sessions/([a-f0-9]{32})(?:/(evidence|calls))?', path)
            if not match:
                raise RemoteError('endpoint_unknown', 404)
            sid, action = match.groups()
            if method == 'DELETE' and action is None:
                self._delete(sid)  # idempotent cleanup, including lost create replies
                self._publish_control()
                return 200, {'session_id': sid, 'status': 'deleted'}
            value = self._session(sid)
            if method == 'POST' and action == 'evidence':
                return 200, self._evidence(sid, value, EvidenceRequest.model_validate(payload))
            if method == 'POST' and action == 'calls':
                return 200, self._call(sid, value, CallRequest.model_validate(payload)).model_dump()
            raise RemoteError('endpoint_unknown', 404)

    def _evidence(self, sid, value, request):
        ordinal = value.ordinal + 1
        if ordinal >= len(value.turns) or request.turn_id != value.turns[ordinal]['turn_id']:
            raise RemoteError('turn_not_next', 409)
        expected = value.turns[ordinal]['evidence']
        expected_ids = [item['id'] for item in expected]
        if request.evidence_ids != expected_ids or len(set(request.evidence_ids)) != len(request.evidence_ids):
            raise RemoteError('evidence_mismatch', 409)
        expected_images = {item['id']: item for item in expected if 'sha256' in item}
        if (len({image.evidence_id for image in request.images}) != len(request.images)
                or {image.evidence_id for image in request.images} != set(expected_images)):
            raise RemoteError('evidence_mismatch', 409)
        decoded = {}
        for image in request.images:
            if image.sha256 != expected_images[image.evidence_id]['sha256']:
                raise RemoteError('evidence_identity_mismatch', 409)
            decoded[image.evidence_id] = image.decode()
        directory = value.directory / ('turn-' + str(ordinal))
        directory.mkdir()
        paths = {}
        try:
            for image in request.images:
                path = directory / (canonical(image.evidence_id) + MEDIA[image.media_type])
                path.write_bytes(decoded[image.evidence_id])
                paths[image.evidence_id] = path
            value.backend.release(request.turn_id, request.evidence_ids, paths)
        except BaseException:
            shutil.rmtree(directory)
            self._delete(sid)  # backend may already have mutated; never retry a partial release
            raise
        value.ordinal = ordinal
        return {'session_id': sid, 'turn_id': request.turn_id, 'status': 'released'}

    def _call(self, sid, value, request):
        if value.ordinal < 0:
            raise RemoteError('evidence_not_released', 409)
        if request.call_id in value.calls:
            raise RemoteError('call_duplicate', 409)
        if len(value.calls) >= 1024:
            raise RemoteError('call_capacity', 429)
        value.calls.add(request.call_id)  # reserve before any invocation; never execute a duplicate
        def failed(category):
            return CallResponse(session_id=sid, call_id=request.call_id, tool=request.tool,
                                status='error', error=category)
        result = failed('tool_execution_failed')
        try:
            tools = {tool.name: tool for tool in value.backend.tools}
            if request.tool not in tools:
                raise RemoteError('tool_unsupported')
            if list(self.validators[request.tool].iter_errors(request.arguments)):
                raise RemoteError('arguments_invalid')
            response = tools[request.tool].invoke_call(json.dumps(request.arguments), request.call_id)
            if response.status == 'error':
                return failed(response.error)
            images = []
            if len(response.images) > MAX_IMAGES:
                raise RemoteError('image_limit')
            if len(response.evidence_ids) < len(response.images):
                raise RemoteError('image_evidence_missing')
            for index, raw_path in enumerate(response.images):
                path = Path(raw_path)
                # Only session-local, explicitly released or generated outputs.
                if (path.is_symlink() or value.directory.resolve() not in path.resolve().parents
                        or any(p.is_symlink() for p in path.parents if value.directory in p.parents)):
                    raise RemoteError('image_not_released')
                import base64, hashlib, mimetypes
                from .protocol import MAX_IMAGE
                if path.stat().st_size > MAX_IMAGE:
                    raise RemoteError('image_limit')
                data = path.read_bytes()
                image = ImageContent(evidence_id=response.evidence_ids[index], media_type=mimetypes.guess_type(path.name)[0],
                                     sha256=hashlib.sha256(data).hexdigest(), data_base64=base64.b64encode(data).decode())
                image.decode()
                images.append(image)
            result = result.model_copy(update={'status': response.status, 'text': response.text,
                                               'evidence_ids': response.evidence_ids, 'images': images,
                                               'error': response.error})
            result = CallResponse.model_validate(result.model_dump())
        except RemoteError as exc:
            result = failed(exc.category)
        except Exception:
            result = failed('tool_execution_failed')
        finally:
            value.touched = self.clock()
        return result


class ToolsHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, address, service):
        self.service = service
        super().__init__(address, ToolsHandler)

    def service_actions(self):
        self.service.reap()

    def server_close(self):
        try:
            super().server_close()
        finally:
            self.service.close()


class ToolsHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass  # no request bodies, identifiers, tokens or internal exception strings in logs

    def _handle(self):
        try:
            self.connection.settimeout(30)
            if self.headers.get('Transfer-Encoding'):
                raise RemoteError('request_encoding_unsupported')
            length = int(self.headers.get('Content-Length', '0'))
            if length < 0 or length > MAX_BODY:
                raise RemoteError('request_limit', 413)
            # Authenticate before reading potentially sensitive payloads.
            self.server.service.authenticate(self.headers.get('Authorization'))
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise RemoteError('request_incomplete')
            payload = json.loads(raw) if raw else {}
            status, result = self.server.service.dispatch(
                self.command, self.path, payload, authorization=self.headers.get('Authorization'),
                protocol=self.headers.get('X-AMA-Tools-Protocol'))
        except RemoteError as exc:
            status, result = exc.status, {'status': 'error', 'error': exc.category}
        except (ValueError, TypeError, KeyError):
            status, result = 400, {'status': 'error', 'error': 'request_invalid'}
        except Exception:
            status, result = 500, {'status': 'error', 'error': 'service_failed'}
        output = json.dumps(result, allow_nan=False).encode()
        if len(output) > MAX_BODY:
            status, output = 500, b'{"status":"error","error":"response_limit"}'
        try:
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(output)))
            self.send_header('Connection', 'close')
            self.end_headers()
            self.wfile.write(output)
        except OSError:
            pass  # client disconnect never triggers replay
        self.close_connection = True

    do_GET = do_POST = do_DELETE = _handle
