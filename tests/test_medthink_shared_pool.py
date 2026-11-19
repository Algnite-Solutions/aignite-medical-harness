import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ama.model import ModelError
from scripts.medthink_shared_pool import ReplicaPool, SharedPoolModel, run_experiment


def test_pool_routes_to_idle_replica_and_releases_after_error():
    pool = ReplicaPool(['A', 'B'])
    with pool.reserve() as first:
        assert first['endpoint'] == 'A'
        for _ in range(3):
            with pool.reserve() as second:
                assert second['endpoint'] == 'B'
                assert second['active_requests'] == {'A': 1, 'B': 1}
        with pytest.raises(RuntimeError):
            with pool.reserve():
                raise RuntimeError('request failed')
        assert pool.active == [1, 0]
    assert pool.active == [0, 0]


def test_both_roles_use_both_real_http_replicas_and_preserve_requests(tmp_path, monkeypatch):
    received = []
    barrier = threading.Barrier(8)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received.append((self.server.server_port, request))
            barrier.wait(timeout=5)
            content = json.dumps({'choices': [{'message': {
                'role': 'assistant', 'content': 'Final diagnosis: example',
                'reasoning_content': 'Recorded model output.'}, 'finish_reason': 'stop'}],
                'usage': {'completion_tokens': 5}}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    servers = [ThreadingHTTPServer(('127.0.0.1', 0), Handler) for _ in range(2)]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoints = [f'http://127.0.0.1:{s.server_port}/v1' for s in servers]
    pool = ReplicaPool(endpoints)
    monkeypatch.setattr(SharedPoolModel, 'pool', pool)
    monkeypatch.setattr(SharedPoolModel, 'revision', 'test')
    monkeypatch.setenv('POOL_TEST_KEY', 'test')
    monkeypatch.setenv('NO_PROXY', '127.0.0.1,localhost')
    models = [SharedPoolModel('qwen35' if i < 4 else 'qwen35-b', {
        'base_url': endpoints[0], 'model': 'same-model', 'api_key_env': 'POOL_TEST_KEY',
        'temperature': 1.0, 'chat_template_kwargs': {'enable_thinking': True}}, 8,
        tmp_path / f'{i}.jsonl') for i in range(8)]

    def complete(model):
        history = [{'role': 'user', 'content': model.name}]
        return model.complete(history)

    try:
        with ThreadPoolExecutor(8) as executor:
            replies = list(executor.map(complete, models))
        assert len(received) == 8
        assert all(r['reasoning_content'] for r in replies)
        for role in ('qwen35', 'qwen35-b'):
            assert {p for p, req in received if req['messages'][0]['content'] == role} == {
                s.server_port for s in servers}
        assert all(req['temperature'] == 1.0 and req['chat_template_kwargs']['enable_thinking']
                   for _, req in received)
        assert all(m.config['base_url'] == endpoints[0] for m in models)
        assert pool.active == [0, 0]
        for i in range(8):
            events = [json.loads(line) for line in (tmp_path / f'{i}.jsonl').read_text().splitlines()]
            assert [e['kind'] for e in events] == ['provider_route', 'provider_request', 'provider_response']
            assert events[1]['endpoint'] == events[0]['endpoint'] + '/chat/completions'
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()


def test_model_error_releases_reservation_and_restores_config(tmp_path, monkeypatch):
    from scripts import medthink_batch
    pool = ReplicaPool(['A', 'B'])
    monkeypatch.setattr(SharedPoolModel, 'pool', pool)
    monkeypatch.setenv('POOL_TEST_KEY', 'test')
    def fail(*args, **kwargs):
        raise ModelError('model connection failed: TimeoutError')
    monkeypatch.setattr(medthink_batch.RecordedModel, 'complete', fail)
    model = SharedPoolModel('qwen35', {'base_url': 'original', 'model': 'same',
        'api_key_env': 'POOL_TEST_KEY'}, 1, tmp_path / 'events.jsonl')
    with pytest.raises(ModelError):
        model.complete([])
    assert pool.active == [0, 0]
    assert model.config['base_url'] == 'original'


def test_four_replicas_reserve_evenly_under_32_requests():
    from contextlib import ExitStack
    pool = ReplicaPool(['8000', '8001', '8002', '8003'])
    with ExitStack() as stack:
        reservations = [stack.enter_context(pool.reserve()) for _ in range(32)]
        assert pool.active == [8, 8, 8, 8]
        assert {r['endpoint'] for r in reservations} == set(pool.endpoints)
    assert pool.active == [0, 0, 0, 0]


@pytest.mark.parametrize('stop', [False, True])
def test_scheduler_prioritizes_without_pubmed_and_drains(tmp_path, monkeypatch, stop):
    from scripts import medthink_batch as batch
    (tmp_path / 'ama.json').write_text('{}')
    manifest = {'groups': batch.GROUPS, 'case_count': 3, 'case_ids': ['a', 'b', 'c'],
        'repeats': 2, 'expected_runs': 12, 'metric': {}, 'source_snapshot_sha256': {},
        'input_sha256': {}, 'model_config_sha256': batch.sha(tmp_path / 'ama.json')}
    (tmp_path / 'experiment.json').write_text(json.dumps(manifest))
    called = []
    event = threading.Event()
    def job(root, group, case, repeat):
        called.append((group, case, repeat))
        if stop:
            event.set()
        return {'group': group, 'case_id': case, 'repeat': repeat, 'f1': .5, 'failure': None}
    monkeypatch.setattr(batch, 'run_job', job)
    run_experiment(tmp_path, 2, ['without_pubmed', 'full_tools'], event)
    progress = json.loads((tmp_path / 'progress.json').read_text())
    if stop:
        assert 1 <= len(called) <= 2
        assert progress['status'] == 'stopped'
        assert all(group == 'without_pubmed' for group, _, _ in called)
        assert not (tmp_path / 'results.json').exists()
    else:
        assert len(called) == len(set(called)) == 12
        assert all(group == 'without_pubmed' for group, _, _ in called[:6])
        assert all(group == 'full_tools' for group, _, _ in called[6:])
        assert progress['status'] == 'completed'
        assert len(json.loads((tmp_path / 'results.json').read_text())) == 12
