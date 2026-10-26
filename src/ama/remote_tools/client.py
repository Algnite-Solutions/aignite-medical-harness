"""No-retry HTTP client and a per-episode adapter for the existing Agent loop."""
from __future__ import annotations

from contextlib import contextmanager
import base64
import hashlib
import http.client
import json
import mimetypes
import os
from pathlib import Path
import socket
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import Field, model_validator

from ..tools import Tool, ToolResult
from .protocol import (PROTOCOL, MAX_BODY, MAX_IMAGE, MEDIA, CallResponse, EvidenceRequest,
                       ImageContent, Info, DataIdentity, RemoteError, Strict, parameter_validator, schema_digest)


class ClientConfig(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-tools-client-v1$')
    base_url: str
    token_env: str = Field(pattern=r'^[A-Za-z_][A-Za-z0-9_]*$')
    code_version: str = Field(min_length=1)
    environment_id: str = Field(min_length=1)
    data: DataIdentity
    tool_schema_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    connect_timeout_seconds: float = Field(default=5.0, gt=0)
    request_timeout_seconds: float = Field(default=60.0, gt=0)

    @model_validator(mode='after')
    def endpoint(self):
        value = urlsplit(self.base_url)
        if (value.scheme not in {'http', 'https'} or not value.hostname or value.username or value.password
                or value.query or value.fragment or value.path not in {'', '/'}):
            raise ValueError('invalid tools endpoint')
        return self


class RemoteTool(Tool):
    def __init__(self, spec, session):
        super().__init__(spec.name, spec.description, spec.parameters, lambda: None)
        self.session = session

    def invoke(self, arguments):
        # Direct library calls also get unique IDs; Agent uses its actual model ID.
        return self.invoke_call(arguments, uuid4().hex)

    def invoke_call(self, arguments, call_id):
        args = json.loads(arguments)
        if not isinstance(args, dict):
            raise RemoteError('arguments_invalid')
        return self.session.call(call_id, self.name, args)


class RemoteClient:
    def __init__(self, config: ClientConfig):
        self.config = config
        self.events = []

    def request(self, method, path, payload=None):
        token = os.environ.get(self.config.token_env)
        if not token:
            raise RemoteError('token_missing')
        url = urlsplit(self.config.base_url)
        connection_class = http.client.HTTPSConnection if url.scheme == 'https' else http.client.HTTPConnection
        connection = connection_class(url.hostname, url.port, timeout=self.config.connect_timeout_seconds)
        try:
            body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
            if body is not None and len(body) > MAX_BODY:
                raise RemoteError('request_limit')
            connection.connect()
            connection.sock.settimeout(self.config.request_timeout_seconds)
            connection.request(method, path, body, {'Authorization': 'Bearer ' + token,
                'X-AMA-Tools-Protocol': PROTOCOL, 'Content-Type': 'application/json'})
            response = connection.getresponse()
            raw = response.read(MAX_BODY + 1)
            if len(raw) > MAX_BODY:
                raise RemoteError('response_limit')
            value = json.loads(raw)
            if response.status not in {200, 201}:
                # Never reflect arbitrary HTTP/server/proxy text to model logs.
                category = value.get('error') if isinstance(value, dict) else None
                import re
                if not isinstance(category, str) or not re.fullmatch('[a-z][a-z0-9_]{0,95}', category):
                    category = 'http_failed'
                raise RemoteError(category, response.status)
            return value
        except (TimeoutError, socket.timeout):
            raise RemoteError('transport_timeout') from None
        except (OSError, http.client.HTTPException):
            raise RemoteError('transport_disconnected') from None
        except (ValueError, TypeError) as exc:
            if isinstance(exc, RemoteError):
                raise
            raise RemoteError('response_invalid') from None
        finally:
            connection.close()

    def info(self):
        try:
            info = Info.model_validate(self.request('GET', '/v1/info'))
        except ValueError as exc:
            if isinstance(exc, RemoteError):
                raise
            raise RemoteError('protocol_mismatch') from None
        c = self.config
        if info.cleanup_failures:
            raise RemoteError('session_cleanup_failed')
        if info.code_version != c.code_version or info.environment_id != c.environment_id:
            raise RemoteError('environment_mismatch')
        if schema_digest(info.tools) != info.tool_schema_sha256 or info.tool_schema_sha256 != c.tool_schema_sha256:
            raise RemoteError('tool_schema_mismatch')
        if info.data != c.data:
            raise RemoteError('data_identity_mismatch')
        if not info.tools or len({t.name for t in info.tools}) != len(info.tools):
            raise RemoteError('tool_schema_mismatch')
        for spec in info.tools:
            parameter_validator(spec.parameters)
        return info

    @contextmanager
    def session(self, episode_id, cache_directory):
        event = {'kind': 'remote_session', 'episode_id': episode_id, 'status': 'error'}
        self.events.append(event)
        value = None
        try:
            info = self.info()
            value = RemoteSession(self, info, cache_directory, episode_id)
            event['session_id'] = value.session_id
            response = self.request('POST', '/v1/sessions', {'session_id': value.session_id,
                'episode_id': episode_id, 'data_version': self.config.data.version,
                'registration_sha256': self.config.data.registration_sha256,
                'tool_schema_sha256': self.config.tool_schema_sha256})
            if response != {'session_id': value.session_id, 'status': 'created'}:
                raise RemoteError('response_pair_mismatch')
            event['status'] = 'ok'
        except BaseException as exc:
            event['error'] = exc.category if isinstance(exc, RemoteError) else 'session_initialization_failed'
            if value is not None:
                value.close()
            raise
        try:
            yield value
        finally:
            value.close()  # also attempts DELETE if create response was lost; never retries POST


class RemoteSession:
    def __init__(self, client, info, cache_directory, episode_id):
        self.client, self.info = client, info
        self.session_id = uuid4().hex
        self.episode_id = episode_id
        self.turn_id = None
        self.cache_directory = Path(cache_directory) / self.session_id
        self.cache_directory.mkdir(parents=True, exist_ok=False)
        self.tools = [RemoteTool(spec, self) for spec in info.tools]
        self.events = []
        self.poisoned = False
        self.cleanup_error = None
        self.closed = False

    def _post(self, action, payload):
        if self.poisoned or self.closed:
            raise RemoteError('session_uncertain')
        try:
            return self.client.request('POST', '/v1/sessions/' + self.session_id + '/' + action, payload)
        except BaseException:
            self.poisoned = True
            raise

    def _event(self, kind, **values):
        event = {'kind': kind, 'session_id': self.session_id, 'episode_id': self.episode_id,
                 'turn_id': self.turn_id, **values}
        self.events.append(event)
        self.client.events.append(event)
        return event

    def release(self, turn, dataset_directory):
        event = self._event('remote_evidence', turn_id=turn.id, status='error')
        try:
            images = []
            for evidence in turn.evidence:
                if evidence.file:
                    from ..regression.inputs import artifact_file
                    path = artifact_file(Path(dataset_directory) / 'artifacts', evidence.file)
                    if path.stat().st_size > MAX_IMAGE:
                        raise RemoteError('image_limit')
                    content = path.read_bytes()
                    image = ImageContent(evidence_id=evidence.id, media_type=mimetypes.guess_type(path.name)[0],
                        sha256=hashlib.sha256(content).hexdigest(), data_base64=base64.b64encode(content).decode())
                    image.decode()
                    images.append(image)
            payload = EvidenceRequest(turn_id=turn.id, evidence_ids=[e.id for e in turn.evidence], images=images)
            response = self._post('evidence', payload.model_dump())
            if response != {'session_id': self.session_id, 'turn_id': turn.id, 'status': 'released'}:
                self.poisoned = True
                raise RemoteError('response_pair_mismatch')
            self.turn_id = turn.id
            event['status'] = 'ok'
        except BaseException as exc:
            event['error'] = exc.category if isinstance(exc, RemoteError) else 'evidence_release_failed'
            self.poisoned = True
            raise

    def call(self, call_id, name, arguments):
        event = self._event('remote_call', call_id=call_id, tool=name, status='error')
        try:
            result = CallResponse.model_validate(self._post('calls', {
                'call_id': call_id, 'tool': name, 'arguments': arguments}))
            if (result.session_id, result.call_id, result.tool) != (self.session_id, call_id, name):
                raise RemoteError('response_pair_mismatch')
            # Validate every returned image before writing or releasing any of them.
            decoded = [(image, image.decode()) for image in result.images]
            images = []
            for image, content in decoded:
                path = self.cache_directory / (hashlib.sha256(content).hexdigest() + MEDIA[image.media_type])
                path.write_bytes(content)
                images.append(path)
            event.update(status=result.status, error=result.error)
            return ToolResult(result.text, images, result.evidence_ids, result.status, result.error)
        except BaseException as exc:
            self.poisoned = True
            event['error'] = exc.category if isinstance(exc, RemoteError) else 'response_invalid'
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise RemoteError(event['error']) from None

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            response = self.client.request('DELETE', '/v1/sessions/' + self.session_id)
            if response != {'session_id': self.session_id, 'status': 'deleted'}:
                raise RemoteError('response_pair_mismatch')
        except BaseException as exc:
            self.cleanup_error = (exc.category if isinstance(exc, RemoteError) else
                                  'cleanup_interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'cleanup_failed')
            if not isinstance(exc, Exception):
                raise
        finally:
            self._event('remote_cleanup', status='error' if self.cleanup_error else 'ok', error=self.cleanup_error)
        # Deliberately retain bounded result images under the run directory: history
        # and later scoring must not reference already-deleted temporary paths.
