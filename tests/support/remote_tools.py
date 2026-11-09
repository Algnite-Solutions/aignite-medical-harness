"""Shared synthetic helpers extracted without changing their behavior."""
import base64
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import socket
import threading
import time
from PIL import Image
import pytest
from ama.agent import Agent
from ama.cli import _eval_run
from ama.data import load_dataset
from ama.model import ModelError
from ama.remote_tools.client import ClientConfig, RemoteClient
from ama.remote_tools.data import Registration, RegisteredData, ToolSession, _write_store
from ama.remote_tools.protocol import (PROTOCOL, CallResponse, EvidenceRequest, ImageContent, RemoteError,
                                       canonical, schema_digest, tool_specs)
from ama.remote_tools.service import ToolService, ToolsHTTPServer
from ama.regression.inputs import digest
from ama.runner import execute
from ama.tools import Tool, ToolResult
from tests.support.fakes import FakeModel, call, calls, decision

PARAMETERS = {'type': 'object', 'properties': {'mode': {'type': 'string'},
              'count': {'type': 'integer', 'minimum': 1}}, 'additionalProperties': False}

def png(color):
    stream = BytesIO()
    Image.new('RGB', (2, 2), color).save(stream, format='PNG')
    return stream.getvalue()

class FixtureSession(ToolSession):
    def __init__(self, episode_id, work_directory):
        self.episode_id, self.directory = episode_id, work_directory
        self.images = {}
        self.count = 0
        self.closed = False
        self.fail_release = False
        self.tools = [Tool('read', 'Synthetic contract tool, tests only', PARAMETERS, self.read)]

    def release(self, turn_id, evidence_ids, images):
        self.images.update(images)
        if self.fail_release:
            self.count += 10
            raise ValueError('PRIVATE partially mutated backend')

    def read(self, mode='ok', count=1):
        self.count += count
        text = json.dumps({'episode': self.episode_id, 'count': self.count})
        if mode == 'raise':
            raise ValueError('PRIVATE tool internals')
        if mode == 'structured_error':
            return {'error': 'PRIVATE upstream error'}
        if mode == 'partial':
            return ToolResult(text, evidence_ids=['tool-data'], status='partial', error='one_backend_failed')
        if mode == 'error':
            return ToolResult('failed', status='error', error='backend_failed')
        if mode == 'too_long':
            return ToolResult('x' * (2 * 1024 * 1024 + 1), evidence_ids=['must-not-release'])
        if mode == 'contradictory':
            return ToolResult(text, status='ok', error='must_not_pass')
        if mode in {'image', 'no_image_id'}:
            return ToolResult(text, images=[self.images['image-1']],
                              evidence_ids=['image-output'] if mode == 'image' else [])
        if mode == 'future_image':
            return ToolResult(text, images=[self.directory.parent.parent / 'dataset/artifacts/future.png'], evidence_ids=['future'])
        if mode == 'slow':
            time.sleep(0.1)
        return ToolResult(text, evidence_ids=['tool-data'])

    def close(self):
        self.closed = True

class FixtureAdapter:
    name = 'test-only'
    version = 'test-only-v1'
    image_tools = True

    def definitions(self, data):
        return tool_specs(FixtureSession('definition', None).tools)

    def open(self, data, episode_id, work_directory):
        data.case(episode_id)
        return FixtureSession(episode_id, work_directory)

class DirectClient(RemoteClient):
    """Same wire serialization/models, deterministic dispatch without a socket."""
    def __init__(self, config, service):
        super().__init__(config)
        self.service, self.requests = service, []

    def request(self, method, path, payload=None):
        self.requests.append((method, path, deepcopy(payload)))
        _, response = self.service.dispatch(method, path, json.loads(json.dumps(payload)) if payload is not None else {},
                    authorization='Bearer synthetic-token', protocol=PROTOCOL)
        return json.loads(json.dumps(response))

@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setenv('AMA_TEST_TOOLS_TOKEN', 'synthetic-token')
    dataset = tmp_path / 'dataset'
    (dataset / 'artifacts').mkdir(parents=True)
    (dataset / 'artifacts/first.png').write_bytes(png('red'))
    (dataset / 'artifacts/future.png').write_bytes(png('blue'))
    episodes = []
    for eid in ('case-A', 'case-B'):
        episodes.append({'id': eid, 'turns': [
            {'id': 't1', 'evidence': [{'id': 'hpi', 'text': 'synthetic presentation'},
                                   {'id': 'image-1', 'file': 'artifacts/first.png'}]},
            {'id': 't2', 'evidence': [{'id': 'later', 'text': 'synthetic later observation'},
                                   {'id': 'image-2', 'file': 'artifacts/future.png'}]}]})
    (dataset/'dataset.json').write_text(json.dumps({'schema': 'ama-dataset', 'name': 'synthetic', 'splits': {'test': ['case-A','case-B']}}))
    (dataset/'episodes.jsonl').write_text(''.join(json.dumps(ep)+'\n' for ep in episodes))
    (dataset/'instructions.txt').write_text('Synthetic caption task.')
    (dataset/'targets.jsonl').write_text(''.join(json.dumps({'id': ep['id'], 'turns': {
        t['id']: {'answer': {'caption': 'synthetic'}} for t in ep['turns']}})+'\n' for ep in episodes))
    (dataset/'eval.json').write_text('{"scorer":"rocov2"}')
    turns = []
    for ep in episodes:
        for ordinal, turn in enumerate(ep['turns']):
            policy = [{'id': ev['id'], **({'sha256': digest(dataset/ev['file'])} if ev.get('file') else {})}
                      for ev in turn['evidence']]
            turns.append((ep['id'], ordinal, turn['id'], json.dumps(policy)))
    registered = tmp_path/'registered'
    registered.mkdir()
    _write_store(registered, {'case-A': {'counter': 0}, 'case-B': {'counter': 0}}, [], turns)
    specs = FixtureAdapter().definitions(None)
    r = Registration.model_validate({'schema': 'ama-tools-registration-v1', 'adapter': 'test-only',
          'adapter_version': 'test-only-v1', 'data_version': 'synthetic-v1', 'source_lock_sha256': '1'*64,
          'input_lock_sha256': '2'*64, 'tool_lock_sha256': '3'*64, 'source_files': {},
          'database_sha256': digest(registered/'data.sqlite3'), 'tool_schema_sha256': schema_digest(specs),
          'episodes': 2, 'turns': 4})
    (registered/'registration.json').write_text(json.dumps(r.model_dump(by_alias=True)))
    data = RegisteredData(registered, digest(registered/'registration.json'), adapters={'test-only': FixtureAdapter})
    service = ToolService(data, code_version='synthetic-code', environment_id='candidate-test',
                          token_env='AMA_TEST_TOOLS_TOKEN', work_directory=tmp_path/'server-work')
    cfg = ClientConfig.model_validate({'schema': 'ama-tools-client-v1', 'base_url': 'http://127.0.0.1:1',
          'token_env': 'AMA_TEST_TOOLS_TOKEN', 'code_version': 'synthetic-code', 'environment_id': 'candidate-test',
          'data': data.identity().model_dump(), 'tool_schema_sha256': schema_digest(specs)})
    client = DirectClient(cfg, service)
    yield dataset, data, service, client
    service.close()
