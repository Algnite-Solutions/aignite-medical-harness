import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('gateway_pool', Path(__file__).resolve().parents[1] / 'scripts/confidence_gateway_pool.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def config(path):
    return {'artifact_identity': {}, 'binding_store': str(path),
        'hosts': [{'workflow': 'first'}, {'workflow': 'second'}]}


def test_completed_request_affinity_survives_router_restart_and_host_reordering(tmp_path):
    c = config(tmp_path / 'bindings.sqlite3')
    a = module.Pool(c)
    a.health = [True, True]
    index = a.reserve('saved-id', '/v1/chat/completions')
    workflow = a.rows[index]['workflow']
    a.release(index)
    a.bindings.close()
    c['hosts'].reverse()
    b = module.Pool(c)
    b.health = [True, True]
    index = b.reserve('saved-id', '/v1/chat/completions')
    assert b.rows[index]['workflow'] == workflow
    b.release(index)


def test_unavailable_prior_gateway_is_not_replaced_with_a_fresh_answer(tmp_path):
    pool = module.Pool(config(tmp_path / 'bindings.sqlite3'))
    pool.health = [True, True]
    old = pool.reserve('saved-id', '/v1/chat/completions')
    pool.release(old)
    pool.health[old] = None
    with pytest.raises(RuntimeError, match='do not redraw'):
        pool.reserve('saved-id', '/v1/chat/completions')
    fresh = pool.reserve('new-id', '/v1/chat/completions')
    assert fresh != old
    pool.release(fresh)
    assert pool.active == [0, 0]


def test_available_gateways_share_fresh_requests_and_removal_keeps_old_affinity(tmp_path):
    c = config(tmp_path / 'bindings.sqlite3')
    pool = module.Pool(c)
    pool.health = [True, True]
    first = pool.reserve('one', '/v1/chat/completions')
    second = pool.reserve('two', '/v1/chat/completions')
    assert first != second
    pool.release(first)
    pool.release(second)
    pool.bindings.close()
    c['hosts'] = [c['hosts'][second]]
    restored = module.Pool(c)
    restored.health = [True]
    with pytest.raises(RuntimeError, match='no longer configured'):
        restored.reserve('one', '/v1/chat/completions')
