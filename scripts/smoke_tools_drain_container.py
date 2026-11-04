#!/usr/bin/env python3
"""Synthetic-only Docker HTTP drain/SIGTERM smoke; never uses NAS or a model.

Run with the reviewed installed ama package on the Docker host. --image must be
an existing immutable tools image ID. No image build/pull or shared deployment.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from ama.importers.mimic_cdm import make_case_tools
from ama.remote_tools.data import Registration, _write_store
from ama.remote_tools.protocol import schema_digest, tool_specs
from ama.regression.inputs import digest


def docker(*args):
    return subprocess.check_output(['docker', *args], stderr=subprocess.PIPE, timeout=60).decode().strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', args.image):
        parser.error('an immutable local image ID is required')
    if args.output.exists():
        parser.error('output must be new')
    inspection = json.loads(docker('image', 'inspect', args.image))[0]
    labels = inspection['Config'].get('Labels', {})
    if labels.get('org.ama.image.role') != 'tools':
        parser.error('tools image role required')
    result = {'schema': 'ama-synthetic-drain-smoke-v1', 'status': 'failed',
              'image_id': args.image, 'code_sha': labels.get('org.opencontainers.image.revision'),
              'acceptance': 'not_run', 'scope': 'synthetic-container-http-drain-and-sigterm'}
    name = 'ama-drain-smoke-' + uuid4().hex[:12]
    started = False
    try:
        with tempfile.TemporaryDirectory(prefix='ama-drain-smoke-') as temporary:
            root = Path(temporary)
            data = root / 'data'; data.mkdir()
            control = root / 'control'; control.mkdir(); control.chmod(0o777)
            case = {'hadm_id': 'synthetic-case', 'hpi': 'Synthetic test only', 'pe': 'Synthetic PE',
                    'labs': [], 'microbiology': [], 'imaging': []}
            specs = tool_specs(make_case_tools({'cases': {'synthetic-case': case}, 'mapping': []}, 'synthetic-case'))
            _write_store(data, {'synthetic-case': case}, [], [('synthetic-case', 0, 't1', '[{"id":"hpi"}]')])
            registration = Registration.model_validate({'schema': 'ama-tools-registration-v1',
                'adapter': 'mimic-cdm', 'adapter_version': 'mimic-cdm-read-v1',
                'data_version': 'synthetic-drain-v1', 'source_lock_sha256': '1'*64,
                'input_lock_sha256': '2'*64, 'tool_lock_sha256': '3'*64, 'source_files': {},
                'database_sha256': digest(data / 'data.sqlite3'), 'tool_schema_sha256': schema_digest(specs),
                'episodes': 1, 'turns': 1})
            registration_path = data / 'registration.json'
            registration_path.write_text(json.dumps(registration.model_dump(by_alias=True)))
            server = root / 'server.json'
            server.write_text(json.dumps({'schema': 'ama-tools-server-v1', 'data_directory': '/data',
                'registration_sha256': digest(registration_path), 'code_version': labels['org.opencontainers.image.revision'],
                'environment_id': name, 'token_env': 'AMA_SYNTHETIC_SMOKE_TOKEN',
                'work_directory': '/work/sessions', 'control_directory': '/control', 'host': '0.0.0.0', 'port': 8080}))
            server.chmod(0o444)
            token = uuid4().hex
            os.environ['AMA_SYNTHETIC_SMOKE_TOKEN'] = token
            docker('run', '-d', '--name', name, '--pull', 'never', '--read-only', '--cap-drop', 'ALL',
                '--security-opt', 'no-new-privileges:true', '--user', '10001:10001',
                '--tmpfs', '/work:rw,nosuid,nodev,uid=10001,gid=10001',
                '-p', '127.0.0.1::8080', '-e', 'AMA_SYNTHETIC_SMOKE_TOKEN',
                '--mount', f'type=bind,src={data},dst=/data,readonly',
                '--mount', f'type=bind,src={server},dst=/etc/ama/server.json,readonly',
                '--mount', f'type=bind,src={control},dst=/control', args.image)
            started = True
            port = json.loads(docker('inspect', name))[0]['NetworkSettings']['Ports']['8080/tcp'][0]['HostPort']
            def request(method, path, payload=None):
                req = Request(f'http://127.0.0.1:{port}' + path,
                    data=json.dumps(payload).encode() if payload is not None else None,
                    method=method, headers={'Authorization': 'Bearer ' + token,
                        'X-AMA-Tools-Protocol': 'ama-tools-v1', 'Content-Type': 'application/json'})
                with urlopen(req, timeout=5) as response:
                    return json.load(response)
            deadline = time.monotonic() + 30
            while True:
                try:
                    request('GET', '/v1/info'); break
                except (OSError, URLError):
                    if time.monotonic() >= deadline: raise
                    time.sleep(0.2)
            def create():
                sid = uuid4().hex
                request('POST', '/v1/sessions', {'session_id': sid, 'episode_id': 'synthetic-case',
                    'data_version': registration.data_version, 'registration_sha256': digest(registration_path),
                    'tool_schema_sha256': registration.tool_schema_sha256})
                return sid
            sid = create()
            request('POST', f'/v1/sessions/{sid}/evidence',
                    {'turn_id': 't1', 'evidence_ids': ['hpi'], 'images': []})
            nonce = uuid4().hex
            (control / 'maintenance.json').write_text(json.dumps({'nonce': nonce}))
            try:
                create()
            except HTTPError as exc:
                assert exc.code == 503
            else:
                raise AssertionError('new session admitted during maintenance')
            status = json.loads((control / 'status.json').read_text())
            assert status['maintenance'] == nonce and status['active_sessions'] == 1
            response = request('POST', f'/v1/sessions/{sid}/calls',
                {'call_id': 'synthetic-call', 'tool': 'physical_examination', 'arguments': {}})
            assert response['status'] == 'ok'
            request('DELETE', f'/v1/sessions/{sid}')
            status = json.loads((control / 'status.json').read_text())
            assert status['active_sessions'] == 0 and status['cleanup_failures'] == 0
            (control / 'maintenance.json').unlink()
            # VM bind mounts may acknowledge host unlink asynchronously. Poll
            # only read-only info until the service observes resume; never replay POST.
            deadline = time.monotonic() + 10
            while True:
                request('GET', '/v1/info')
                resumed = json.loads((control / 'status.json').read_text())
                if resumed['maintenance'] is None:
                    break
                if time.monotonic() >= deadline:
                    raise AssertionError('maintenance removal was not observed')
                time.sleep(0.1)
            create()  # Leave an active session to exercise Docker SIGTERM cleanup.
            docker('stop', '--time', '10', name)
            status = json.loads((control / 'status.json').read_text())
            assert status['closed'] and status['active_sessions'] == 0 and status['cleanup_failures'] == 0
            result.update(status='passed', admission_blocked=True, existing_call_succeeded=True,
                          drain_completed=True, sigterm_active_session_cleanup=True)
    finally:
        if started:
            docker('rm', '-f', name)
        result['container_removed'] = started and not docker('ps', '-aq', '--filter', f'name=^{name}$')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
