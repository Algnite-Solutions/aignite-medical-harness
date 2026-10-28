"""Explicit CDM container lifecycle smoke; no model or benchmark acceptance.

Run on the tools host after deployment. --restart only restarts the owned candidate.
Use a synthetic registered fixture for infrastructure tests, and label that fact
in the accompanying audit; no fake adapter is installed into a production image.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ama.deployment import (CandidateConfig, _compose, _environment, _owned, _probe,
                            _ready, _write, plan)
from ama.remote_tools.client import RemoteClient
from ama.remote_tools.data import RegisteredData
from ama.remote_tools.protocol import RemoteError
from ama.regression.inputs import digest
from ama.data import Turn, Evidence


def verify(config, state, episode_id, restart):
    manifest = _owned(config, state)
    _, _, client_config = plan(config, state)
    host = '127.0.0.1' if config.bind_host == '0.0.0.0' else config.bind_host
    if ':' in host:
        host = '[' + ('::1' if host == '::' else host) + ']'
    client_config = client_config.model_copy(update={'base_url': f'http://{host}:{config.host_port}',
                                                   'token_env': config.token_env})
    client = RemoteClient(client_config)
    data = RegisteredData(config.data_directory, config.registration_sha256)
    if data.registration.adapter != 'mimic-cdm':
        raise RemoteError('lifecycle_adapter_unsupported')
    first_turn = data.turns(episode_id)[0]
    if any('sha256' in item for item in first_turn['evidence']):
        raise RemoteError('lifecycle_image_fixture_unsupported')
    # Only IDs are sent by release(); no model sees this operational probe text.
    turn = Turn(id=first_turn['turn_id'], evidence=[Evidence(id=e['id'], text='lifecycle probe')
                                                  for e in first_turn['evidence']])
    result = {'schema': 'ama-container-lifecycle-v1', 'candidate': config.candidate,
              'status': 'running', 'acceptance': 'not_run', 'scope': 'container_lifecycle',
              'code_sha': config.code_sha, 'images': manifest['images'], 'data': client_config.data.model_dump()}
    _write(state / 'operational-smoke.json', result)
    try:
        _ready(config, state, client_config, wait=False)
        with TemporaryDirectory(prefix='ama-lifecycle-') as cache, ExitStack() as stack:
            sessions = [stack.enter_context(client.session(episode_id, cache)) for _ in range(2)]
            for session in sessions:
                session.release(turn, Path(cache))
                call = session.call('same-call-id-across-isolated-sessions', 'physical_examination', {})
                if call.status != 'ok':
                    raise RemoteError('lifecycle_tool_failed')
            if sessions[0].session_id == sessions[1].session_id:
                raise RemoteError('lifecycle_session_not_isolated')
            sessions[0].close()
            if sessions[0].cleanup_error:
                raise RemoteError('lifecycle_cleanup_failed')
            try:
                client.request('POST', f'/v1/sessions/{sessions[0].session_id}/calls',
                               {'call_id': 'after-delete', 'tool': 'physical_examination', 'arguments': {}})
            except RemoteError as exc:
                if exc.category != 'session_unknown':
                    raise
            else:
                raise RemoteError('lifecycle_deleted_session_visible')
            if sessions[1].call('other-session-still-live', 'physical_examination', {}).status != 'ok':
                raise RemoteError('lifecycle_cross_session_interference')
            if restart:
                old_session = sessions[1].session_id
                _compose(state, 'restart', 'tools', env=_environment(config),
                         timeout=config.stop_grace_seconds + 30)
                _ready(config, state, client_config, wait=True)
                try:
                    client.request('POST', f'/v1/sessions/{old_session}/calls',
                                   {'call_id': 'after-restart', 'tool': 'physical_examination', 'arguments': {}})
                except RemoteError as exc:
                    if exc.category != 'session_unknown':
                        raise
                else:
                    raise RemoteError('lifecycle_restart_retained_session')
            for session in sessions:
                session.close()
                if session.cleanup_error:
                    raise RemoteError('lifecycle_cleanup_failed')
        _compose(state, 'exec', '-T', 'tools', 'python', '-c',
                 "from pathlib import Path; assert not list(Path('/work/sessions').iterdir())",
                 env=_environment(config))
        if digest(Path(config.data_directory) / 'data.sqlite3') != client_config.data.database_sha256:
            raise RemoteError('lifecycle_database_changed')
        _probe(config, client_config)
        result.update(status='passed', isolated_sessions=2, cleanup='verified',
                      restart='verified' if restart else 'not_run', immutable_database='verified')
    except BaseException:
        result.update(status='failed', category='container_lifecycle_failed')
        _write(state / 'operational-smoke.json', result)
        raise
    _write(state / 'operational-smoke.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--episode-id', required=True)
    parser.add_argument('--restart', action='store_true')
    args = parser.parse_args()
    try:
        config = CandidateConfig.model_validate(json.loads(args.config.read_text()))
        result = verify(config, args.state_dir, args.episode_id, args.restart)
        print(json.dumps({k: result[k] for k in ('status', 'scope', 'acceptance', 'restart', 'cleanup')}))
        return 0
    except (ValueError, OSError, KeyError, TypeError):
        print(json.dumps({'status': 'failed', 'acceptance': 'not_run', 'category': 'container_lifecycle_failed'}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
