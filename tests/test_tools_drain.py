"""Operator filesystem control blocks admission without expanding tool-token rights."""
import json

import pytest

from ama.data import load_dataset
from ama.remote_tools.protocol import RemoteError
from test_remote_tools import environment


def test_drain_blocks_new_sessions_but_existing_can_finish(environment, tmp_path):
    dataset, _, service, client = environment
    control = tmp_path / 'control'; control.mkdir()
    service.control_directory = control
    service._publish_control()
    with client.session('case-A', tmp_path / 'cache') as session:
        nonce = 'a' * 32
        (control / 'maintenance.json').write_text(json.dumps({'nonce': nonce}))
        service.reap()
        status = json.loads((control / 'status.json').read_text())
        assert status['maintenance'] == nonce and status['active_sessions'] == 1
        assert 'case-A' not in (control / 'status.json').read_text()
        with pytest.raises(RemoteError, match='service_maintenance'):
            with client.session('case-B', tmp_path / 'other-cache'):
                pytest.fail('maintenance admitted a new case')
        session.release(load_dataset(dataset).episodes[0].turns[0], dataset)
        assert session.call('existing-call', 'read', {}).status == 'ok'
    status = json.loads((control / 'status.json').read_text())
    assert status['active_sessions'] == 0 and status['maintenance'] == nonce
    (control / 'maintenance.json').unlink()
    with client.session('case-B', tmp_path / 'resumed-cache'):
        assert len(service.sessions) == 1


def test_bad_control_fails_closed_and_http_token_has_no_admin_endpoint(environment, tmp_path):
    _, _, service, client = environment
    control = tmp_path / 'control'; control.mkdir()
    service.control_directory = control
    (control / 'maintenance.json').write_text('invalid')
    with pytest.raises(RemoteError, match='service_maintenance'):
        with client.session('case-A', tmp_path / 'cache'):
            pytest.fail('malformed control admitted a case')
    with pytest.raises(RemoteError, match='endpoint_unknown'):
        client.request('POST', '/v1/admin/resume', {})
    assert (control / 'maintenance.json').read_text() == 'invalid'


@pytest.mark.parametrize('active', [False, True])
def test_close_publishes_final_drained_state(environment, tmp_path, active):
    _, _, service, client = environment
    control = tmp_path / 'control'; control.mkdir()
    service.control_directory = control
    if active:
        # Deliberately bypass context-manager cleanup: service shutdown owns it.
        session = client.session('case-A', tmp_path / 'cache')
        session.__enter__()
        assert service.sessions
    service.close()
    status = json.loads((control / 'status.json').read_text())
    assert status['closed'] is True
    assert status['active_sessions'] == 0
    assert status['cleanup_failures'] == 0
    assert not list(service.work_directory.iterdir())
