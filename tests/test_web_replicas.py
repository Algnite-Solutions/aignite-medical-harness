"""Shared routing, task handoff and real Web HTTP orchestration, without GPUs."""
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import threading
import time

import pytest

from ama.model import ModelError, wire_messages
from ama.web import WebApp
from ama.web_replicas import RoutedModel, WebReplicas
from tests.test_web import serve  # noqa: F401
from tests.test_web_medthink import dataset  # noqa: F401
from tests.test_web_search import engine, settled, start


def settings():
    return {'max_inflight': 32, 'per_endpoint': 4, 'replicas': [
        {'host': host, 'base_url': f'http://127.0.0.1:{port}/v1'}
        for host, ports in [('h20', range(8000, 8004)), ('l20x', range(48000, 48004))] for port in ports]}


@pytest.mark.parametrize('configured,served,healthy', [
    ('Qwen3.8-27B', 'Qwen3.8-27B', True),
    ('Qwen3.8-27B', 'Qwen3.5-9B', False),
    ('Qwen3.5-9B', 'Qwen3.5-9B', True),
])
def test_health_checks_configured_model_and_rejects_stale_replicas(tmp_path, monkeypatch, configured, served, healthy):
    import io
    from types import SimpleNamespace
    config = dict(settings(), model=configured)
    pool = WebReplicas(tmp_path, config)
    monkeypatch.setattr('ama.web_replicas.urllib.request.build_opener', lambda *args:
                        SimpleNamespace(open=lambda *args, **kwargs:
                            io.BytesIO(json.dumps({'data': [{'id': served}]}).encode())))
    assert pool.health(0) is healthy


@pytest.fixture
def pooled(tmp_path, monkeypatch, request):
    handoffs, requests = [], []
    lock, gate = threading.Lock(), threading.Event()
    gate.set()

    def handoff(repo, action, *, host):
        with lock:
            handoffs.append((host, action))
        return {'status': 'occupancy_stopped' if action == 'release' else 'occupancy_started'}

    monkeypatch.setattr('ama.web_gpu.handoff', handoff)
    monkeypatch.setattr(WebReplicas, 'health', lambda self, index: True)
    monkeypatch.setattr('ama.web_replicas.subprocess.check_output', lambda *args, **kwargs: '')

    class RecordedModel:
        def __init__(self, name, config, timeout):
            self.name, self.config, self.timeout = name, config, timeout
            self.on_request = None
            self.last_usage, self.last_finish_reason = {'total_tokens': 3}, 'stop'

        def complete(self, history, tools=None, **options):
            request = {'endpoint': self.config['base_url'] + '/chat/completions',
                       'payload': {'model': self.config['model'], 'messages': wire_messages(history)}}
            if self.on_request:
                self.on_request(request)
            with lock:
                requests.append(copy.deepcopy(request))
            assert gate.wait(5)
            pixels = any(isinstance(m.get('content'), list) for m in history)
            if pixels:
                body = 'Visible opacity.'
            elif tools and history[-1]['role'] != 'tool':
                return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': 'read', 'type': 'function',
                    'function': {'name': 'analyze_images', 'arguments': json.dumps({
                        'image_ids': ['image-6'], 'query': 'Describe visible findings.'})}}]}
            elif str(history[-1]['content']).startswith('Based only'):
                body = '{"answer":"Beta"}'
            else:
                body = 'Final diagnosis: Beta'
            return {'role': 'assistant', 'content': body, 'reasoning_content': 'Test reasoning.'}

    monkeypatch.setattr(engine(), 'Model', RecordedModel)
    path = tmp_path / 'pool.json'
    pool_config = settings()
    if getattr(request, 'param', 8) == 6:
        pool_config['replicas'] = [r for r in pool_config['replicas'] if r['host'] == 'h20'] + [
            {'host':'a100','base_url':f'http://127.0.0.1:{p}/v1'} for p in (18000,18001)]
        pool_config['max_inflight'] = 24
    if getattr(request, 'param', 8) == 4:
        pool_config['replicas'] = [r for r in pool_config['replicas'] if r['host'] == 'h20']
        pool_config['max_inflight'] = 16
    if getattr(request, 'param', 8) == 12:
        pool_config['replicas'] = [r for r in pool_config['replicas'] if r['host'] == 'h20'] + [
            {'host': 'l20', 'base_url': f'http://127.0.0.1:{p}/v1'} for p in range(38000, 38008)]
        pool_config['max_inflight'] = 48
    path.write_text(json.dumps({'web_pool': pool_config, 'models': {
        name: {'model': 'Qwen3.5-9B', 'base_url': f'http://127.0.0.1:{port}/v1', 'api_key_env': 'TEST'}
        for name, port in [('qwen35', 8000), ('qwen35-b', 8001)]}}))
    app = WebApp(path, tmp_path / 'pool-runs', model_factory=RecordedModel)
    return app, handoffs, requests, gate


def test_all_frontend_selectors_default_to_one_shared_model(serve, dataset, pooled):
    app, handoffs, requests, _ = pooled
    client = serve(app=app)
    for route in ['/api/config', '/api/search/config', '/api/tool-tests/config']:
        value = client.request(route)[1]
        assert [m['id'] for m in value['models']] == ['qwen35-pool']
        assert value['models'][0]['label'] == 'Qwen3.5-9B · 8 GPU 共享池'
    cfg = client.request('/api/search/config')[1]
    assert cfg['defaults']['max_inflight'] == 32
    assert len(cfg['replica_pool']['replicas']) == 8
    assert cfg['defaults']['candidates'] == cfg['defaults']['eval_samples'] == 8
    assert not requests and not handoffs


def test_eight_parallel_chat_requests_use_all_ports_and_share_handoff(serve, pooled):
    app, handoffs, requests, gate = pooled
    client = serve(app=app)
    gate.clear()
    sessions = [client.new_session(model='qwen35-pool') for _ in range(8)]
    for session in sessions:
        status, _, _ = client.request(f"/api/sessions/{session['id']}/messages", {'text': 'Reply briefly.'})
        assert status == 202
    for _ in range(300):
        if len(requests) == 8:
            break
        time.sleep(.01)
    assert len(requests) == 8
    assert {r['endpoint'].removesuffix('/chat/completions') for r in requests} == set(app.replicas.endpoints)
    assert sorted(handoffs) == [('h20', 'release'), ('l20x', 'release')]
    gate.set()
    for session in sessions:
        assert client.settled(session['id'])['status'] == 'idle'
    assert sorted(handoffs) == [('h20', 'release'), ('h20', 'restore'), ('l20x', 'release'), ('l20x', 'restore')]
    assert not any(v['active'] for v in app.replicas.snapshot().values())


def test_search_agent_vision_and_probes_share_eight_ports(serve, dataset, pooled):
    app, handoffs, requests, _ = pooled
    client = serve(app=app)
    value = settled(client, start(client, model='qwen35-pool', candidates=8, eval_samples=8, max_inflight=32))
    assert value['report']['status'] == 'completed' and value['report']['prediction'] == 'Beta'
    assert set(value['report']['endpoints']) == set(app.replicas.endpoints)
    assert {r['endpoint'].removesuffix('/chat/completions') for r in requests} == set(app.replicas.endpoints)
    roles = {event['role'] for event in value['events'] if event['kind'] == 'model_request'}
    assert {'agent', 'vision', 'metric_probe'} <= roles
    assert sorted(handoffs) == [('h20', 'release'), ('h20', 'restore'), ('l20x', 'release'), ('l20x', 'restore')]
    assert all(v['requests'] > 0 and v['active'] == 0 for v in app.replicas.snapshot().values())
    assert value['report']['config']['tools'] == ['analyze_images']


def test_parallel_search_runs_share_gpu_lifetime_and_preserve_remaining_active_run(serve, dataset, pooled, monkeypatch):
    app, handoffs, requests, _ = pooled
    app.search.max_active = 2
    gates = [threading.Event(), threading.Event()]
    entered = [threading.Event(), threading.Event()]
    original = engine().Model

    class HeldModel(original):
        def complete(self, history, tools=None, **options):
            index = 1 if 'Hold second run' in json.dumps(history) else 0
            entered[index].set()
            assert gates[index].wait(5)
            return super().complete(history, tools=tools, **options)

    monkeypatch.setattr(engine(), 'Model', HeldModel)
    client = serve(app=app)
    first = start(client, model='qwen35-pool', depth=0, tools=[], instruction='Hold first run')
    second = start(client, model='qwen35-pool', depth=0, tools=[], instruction='Hold second run')
    assert all(event.wait(3) for event in entered)
    listing = client.request('/api/search/runs')[1]
    assert set(listing['active_ids']) == {first['id'], second['id']}
    assert listing['parallel_runs'] == 2
    assert client.request('/api/search/runs', {'case_id': first['case_id']})[0] == 409
    assert len(app.replicas.tasks) == 2
    gates[0].set()
    assert settled(client, first)['report']['status'] == 'completed'
    assert client.request('/api/search/runs')[1]['active'] == second['id']
    assert app.replicas.tasks == {second['id']}
    assert sorted(handoffs) == [('h20', 'release'), ('l20x', 'release')]
    gates[1].set()
    assert settled(client, second)['report']['status'] == 'completed'
    assert client.request('/api/search/runs')[1]['active_ids'] == []
    assert sorted(handoffs) == [('h20', 'release'), ('h20', 'restore'), ('l20x', 'release'), ('l20x', 'restore')]


@pytest.mark.parametrize('pooled', [12], indirect=True)
def test_twelve_replica_default_is_within_search_request_validation(serve, dataset, pooled):
    app, _, _, _ = pooled
    client = serve(app=app)
    config = client.request('/api/search/config')[1]
    assert config['defaults']['max_inflight'] == 32
    status, run, _ = client.request('/api/search/runs', {'case_id': 'medthink-test-000001', 'depth': 0, 'tools': []})
    assert status == 202, run
    assert settled(client, run)['report']['status'] == 'completed'


@pytest.mark.parametrize('pooled', [4], indirect=True)
def test_h20_only_pool_removes_retired_host_from_all_routes_and_requests(serve, dataset, pooled):
    app, handoffs, requests, _ = pooled
    client = serve(app=app)
    expected = {f'http://127.0.0.1:{port}/v1' for port in range(8000, 8004)}
    for route in ['/api/config', '/api/search/config', '/api/tool-tests/config']:
        config = client.request(route)[1]
        assert config['models'][0]['label'] == 'Qwen3.5-9B · 4 GPU 共享池'
        assert set(config['models'][0]['base_urls']) == expected
    search_config = client.request('/api/search/config')[1]
    assert search_config['defaults']['max_inflight'] == 16
    assert set(search_config['replica_pool']['replicas']) == expected
    assert client.request('/api/health')[1]['total_replicas'] == 4
    value = settled(client, start(client, model='qwen35-pool', candidates=8, eval_samples=8))
    assert value['report']['status'] == 'completed'
    assert set(value['report']['endpoints']) == expected
    assert {r['endpoint'].removesuffix('/chat/completions') for r in requests} == expected
    assert {'agent', 'vision', 'metric_probe'} <= {e['role'] for e in value['events'] if e['kind'] == 'model_request'}
    assert handoffs == [('h20', 'release'), ('h20', 'restore')]


def test_failed_host_is_excluded_before_any_model_call(pooled, monkeypatch):
    app, _, _, _ = pooled
    monkeypatch.setattr('ama.web_gpu.handoff', lambda repo, action, host:
                        {'status': 'connection_failed' if host == 'l20x' else 'occupancy_stopped'})
    preparation = app.replicas.begin('job')
    assert preparation['status'] == 'ready'
    for index in range(12):
        with app.replicas.reserve() as selected:
            assert app.replicas.rows[selected]['host'] == 'h20'
    assert sum(row['enabled'] for row in app.replicas.snapshot().values()) == 4
    app.replicas.end('job')


def test_cancelling_pooled_search_releases_slots_and_both_hosts(serve, dataset, pooled):
    app, handoffs, requests, gate = pooled
    client = serve(app=app)
    gate.clear()
    run = start(client, model='qwen35-pool', candidates=8, eval_samples=8, max_inflight=32)
    for _ in range(200):
        if len(requests) >= 2:
            break
        time.sleep(.01)
    assert requests
    assert client.request(f"/api/search/runs/{run['id']}/stop", {})[0] == 200
    gate.set()
    value = settled(client, run)
    assert value['report']['status'] == 'cancelled'
    assert not any(row['active'] for row in app.replicas.snapshot().values())
    assert sorted(handoffs) == [('h20', 'release'), ('h20', 'restore'), ('l20x', 'release'), ('l20x', 'restore')]


def test_both_handoffs_fail_without_sending_inference(pooled, monkeypatch):
    app, _, requests, _ = pooled
    monkeypatch.setattr('ama.web_gpu.handoff', lambda *args, **kwargs: {'status': 'connection_failed'})
    with pytest.raises(ModelError, match='Cannot prepare'):
        app.replicas.begin('failed-job')
    assert not requests and not app.replicas.tasks and not app.replicas.prepared


def test_pool_honors_global_and_per_replica_limits(pooled):
    app, _, _, _ = pooled
    pool = app.replicas
    pool.limit, pool.per_endpoint = 8, 1
    release, entered = threading.Event(), threading.Event()
    counts = []
    def request(_):
        with pool.reserve():
            with pool.condition:
                counts.append((sum(pool.active), max(pool.active)))
                if len(counts) == 8:
                    entered.set()
            assert release.wait(5)
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(request, i) for i in range(16)]
        assert entered.wait(5)
        assert len(counts) == 8
        release.set()
        for future in futures:
            future.result()
    assert max(a for a, _ in counts) == 8 and max(b for _, b in counts) == 1


def test_transport_failure_rotates_and_generated_answer_is_not_resampled(pooled, monkeypatch):
    app, _, _, _ = pooled
    seen = []
    class Transport:
        last_usage, last_finish_reason = None, 'stop'
        def __init__(self, name, config, timeout):
            self.config = config
        def complete(self, history, tools=None):
            seen.append(self.config['base_url'])
            if len(seen) == 1:
                raise ModelError('model connection failed: URLError')
            return {'role': 'assistant', 'content': None, 'reasoning_content': 'No final answer.'}
    monkeypatch.setattr('ama.web_replicas.time.sleep', lambda _: None)
    model = RoutedModel(app.replicas, Transport, 'qwen35-pool', app.models['qwen35'], 600)
    result = model.complete([{'role': 'user', 'content': 'test'}])
    assert result['content'] is None and len(seen) == 2 and seen[0] != seen[1]
    assert app.replicas.snapshot()[seen[0]]['cooling_down']
    assert sum(v['active'] for v in app.replicas.snapshot().values()) == 0


@pytest.mark.parametrize('pooled',[6],indirect=True)
def test_h20_and_two_a100_ports_share_the_frontend_pool(pooled):
    app,handoffs,requests,gate=pooled
    pool=app.replicas
    assert len(pool.endpoints)==6 and pool.limit==24
    assert app.get_config()['models'][0]['label']=='Qwen3.5-9B · 6 GPU 共享池'
    pool.begin('a100-pool-check')
    barrier=threading.Barrier(6)
    def one(_):
        with pool.reserve() as index:
            barrier.wait(timeout=3)
            return pool.rows[index]['host'],pool.endpoints[index]
    with ThreadPoolExecutor(max_workers=6) as executor:seen=list(executor.map(one,range(6)))
    assert len({url for host,url in seen})==6
    assert sum(host=='a100' for host,url in seen)==2
    pool.end('a100-pool-check')
    assert sorted(handoffs)==[('a100','release'),('a100','restore'),('h20','release'),('h20','restore')]


def test_a100_gpu_handoff_profile_keeps_h20_and_l20x_separate():
    from ama.web_gpu import PROFILES,ssh_port,REMOTE
    repo=Path(__file__).resolve().parents[1]
    assert PROFILES['a100']['workflow']=='63180104'
    assert PROFILES['a100']['gpus']==[0,1]
    assert PROFILES['a100']['ports']==[8000,8001]
    assert PROFILES['a100']['library'].startswith('/usr/local/cuda/compat:')
    assert PROFILES['h20']['gpus']==[0,1,2,3]
    assert PROFILES['h20']['library']=='/usr/lib64:'
    assert ssh_port(repo,'a100')==50148
    compile(REMOTE,'gpu_handoff_remote','exec')


@pytest.mark.parametrize('pooled',[6],indirect=True)
def test_preempted_a100_is_excluded_and_only_health_verified_ports_rejoin(pooled,monkeypatch):
    app,handoffs,_,_=pooled
    pool=app.replicas
    ready=[True]*6
    monkeypatch.setattr(pool,'health',lambda i:ready[i])
    pool.begin('failover')
    ready[4:]=[False,False]
    pool.refresh_health()
    assert sum(r['enabled'] for r in pool.snapshot().values())==4
    for _ in range(24):
        with pool.reserve() as i:assert i<4
    ready[4:]=[True,True]
    pool.refresh_health()
    assert all(r['enabled'] for r in pool.snapshot().values())
    assert len(handoffs)==2  # Health checks do not release unrelated GPU processes.
    pool.end('failover')
    assert pool.health_thread is None


@pytest.mark.parametrize('pooled',[6],indirect=True)
def test_health_cannot_reenable_a_host_without_verified_gpu_handoff(pooled,monkeypatch):
    app,_,_,_=pooled
    monkeypatch.setattr('ama.web_gpu.handoff',lambda repo,action,host:
                        {'status':'connection_failed' if host=='a100' else 'occupancy_stopped'})
    pool=app.replicas
    pool.begin('unverified')
    pool.refresh_health()
    assert pool.enabled==[True,True,True,True,False,False]
    pool.end('unverified')


@pytest.mark.parametrize('pooled',[6],indirect=True)
def test_h20_batch_does_not_preempt_h20_or_block_idle_a100_restore(pooled,tmp_path,monkeypatch):
    from ama.web_replicas import actual_batch_hosts
    app,handoffs,requests,gate=pooled
    folder=tmp_path/'frozen';folder.mkdir()
    (folder/'plan.json').write_text(json.dumps({'web_pool':{'replicas':[{'host':'h20'}]}}))
    command=f"python {folder}/runner.py --execute"
    assert actual_batch_hosts([command],{'h20','a100'})=={'h20'}
    assert actual_batch_hosts(['python /missing/runner.py --execute'],{'h20','a100'})=={'h20','a100'}
    monkeypatch.setattr('ama.web_replicas.subprocess.check_output',lambda *a,**k:command)
    app.replicas.begin('web-test');result=app.replicas.end('web-test')
    assert result['skipped_batch_hosts']==['h20']
    assert ('h20','restore') not in handoffs and ('a100','restore') in handoffs


@pytest.mark.parametrize('pooled', [12], indirect=True)
def test_expiring_l20_pool_uses_eight_ports_and_falls_back_to_h20(pooled, monkeypatch):
    app, handoffs, _, _ = pooled
    pool = app.replicas
    ready = [True] * 12
    monkeypatch.setattr(pool, 'health', lambda i: ready[i])
    pool.begin('l20-case-studies')
    seen = []
    for _ in range(12):
        with pool.reserve() as i:
            seen.append(pool.endpoints[i])
    assert len(set(seen)) == 12
    ready[4:] = [False] * 8
    pool.refresh_health()
    for _ in range(24):
        with pool.reserve() as i:
            assert i < 4
    assert sum(pool.enabled) == 4
    pool.end('l20-case-studies')
    assert ('l20', 'release') in handoffs


def test_new_profiles_match_current_four_gpu_instances(tmp_path, monkeypatch):
    from ama.web_gpu import PROFILES, ssh_port
    profile = PROFILES['l20']
    assert profile['workflow'] == '63450194'
    assert profile['gpus'] == list(range(4))
    assert profile['ports'] == list(range(8000, 8004))
    (tmp_path/'scripts').mkdir()
    for host, port in [('l20', 50001), ('l20x', 50002)]:
        monkeypatch.delenv(PROFILES[host]['env'], raising=False)
        (tmp_path/'scripts'/PROFILES[host]['script']).write_text(
            'PORT="${1:-${'+PROFILES[host]['env']+':-'+str(port)+'}}"\n')
        assert ssh_port(tmp_path, host) == port
    assert PROFILES['l20x']['workflow'] == '63430098'
    assert PROFILES['l20x']['gpus'] == list(range(4))
