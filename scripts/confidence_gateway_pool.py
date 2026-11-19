"""Loopback HTTP routing only; all Qwen and BERT computation stays on servers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid


class Pool:
    def __init__(self, config):
        self.config = config
        self.rows = config['hosts']
        self.expected = config['artifact_identity']
        self.lock = threading.RLock()
        self.active = [0] * len(self.rows)
        self.total = [0] * len(self.rows)
        self.health = [None] * len(self.rows)
        self.cursor = 0
        binding_path = config.get('binding_store', ':memory:')
        if binding_path != ':memory:':
            Path(binding_path).parent.mkdir(parents=True, exist_ok=True)
        self.bindings = sqlite3.connect(binding_path, check_same_thread=False)
        self.bindings.execute('CREATE TABLE IF NOT EXISTS requests (path TEXT, request_id TEXT, workflow TEXT, PRIMARY KEY(path, request_id))')
        self.bindings.commit()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def refresh(self):
        def one(row):
            try:
                with self.opener.open(row['gateway'] + '/health', timeout=3) as response:
                    state = json.load(response)
                assert state['model'] == 'Qwen3.5-9B' and state['artifact_identity'] == self.expected
                assert state['expert_count'] == 9 and len(state['exposed_tools']) == self.config.get('expected_tool_count', 8)
                assert any(r['ready'] for r in state['replicas'])
                return state
            except (OSError, ValueError, KeyError, AssertionError):
                return None
        with ThreadPoolExecutor(max_workers=len(self.rows)) as executor:
            values = list(executor.map(one, self.rows))
        with self.lock:
            self.health = values

    def snapshot(self):
        with self.lock:
            replicas = []
            template = next((r for r in self.health if r), {})
            for host, state in zip(self.rows, self.health):
                for i, port in enumerate(host['model_ports']):
                    actual = state['replicas'][i] if state else {}
                    replicas.append({'base_url': f'http://127.0.0.1:{port}/v1', 'workflow': host['workflow'],
                        'ready': bool(actual.get('ready')), 'source_gateway': host['gateway']})
            return {**template, 'status': 'ready' if any(r['ready'] for r in replicas) else 'model_unavailable',
                'service_version': 'confidence-gateway-pool-v1', 'model': 'Qwen3.5-9B',
                'artifact_identity': self.expected, 'replicas': replicas,
                'backend_active': list(self.active), 'backend_requests': list(self.total),
                'routing': 'Healthy matching server gateways, least in-flight and round-robin. Idempotency keys stay bound to their original gateway; no answer resampling.'}

    def reserve(self, key, path):
        with self.lock:
            binding = (path, key)
            saved = self.bindings.execute('SELECT workflow FROM requests WHERE path=? AND request_id=?', binding).fetchone()
            if saved:
                matches = [i for i, row in enumerate(self.rows) if row['workflow'] == saved[0]]
                if not matches:
                    raise RuntimeError('The original workflow for this request is no longer configured; do not redraw it')
                index = matches[0]
                if not self.health[index]:
                    raise RuntimeError('The original gateway for this request is unavailable; do not redraw it on another gateway')
            else:
                ready = [i for i, h in enumerate(self.health) if h]
                if not ready:
                    raise RuntimeError('No healthy matching confidence gateway')
                index = min(ready, key=lambda i: (self.active[i], (i - self.cursor) % len(self.rows)))
                self.cursor = (index + 1) % len(self.rows)
                self.bindings.execute('INSERT INTO requests VALUES (?,?,?)', (*binding, self.rows[index]['workflow']))
                self.bindings.commit()
            self.active[index] += 1
            self.total[index] += 1
            return index

    def release(self, index):
        with self.lock:
            self.active[index] -= 1


def serve(config_path):
    config = json.loads(Path(config_path).read_text())
    pool = Pool(config)
    pool.refresh()
    def monitor():
        while True:
            time.sleep(10)
            pool.refresh()
    threading.Thread(target=monitor, daemon=True).start()
    capacity = threading.BoundedSemaphore(64)
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(raw)))
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path == '/health':
                self.send(200, pool.snapshot())
                return
            if self.path == '/v1/models':
                h = pool.snapshot()
                self.send(200 if h['status'] == 'ready' else 503,
                    {'object': 'list', 'data': [{'id': 'Qwen3.5-9B', 'object': 'model'}] if h['status'] == 'ready' else []})
                return
            self.send(404, {'error': 'not_found'})

        def do_POST(self):
            allowed = self.path in ('/v1/chat/completions', '/v1/analyze-image') or (
                self.path.startswith('/v1/experts/') and self.path.endswith('/analyze-image'))
            if not allowed:
                self.send(404, {'error': 'not_found'})
                return
            index = None
            if not capacity.acquire(timeout=30):
                self.send(503, {'error': 'Gateway capacity exceeded'})
                return
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 40 * 1024 * 1024:
                    raise ValueError('Invalid request size')
                body = self.rfile.read(size)
                key = self.headers.get('Idempotency-Key') or uuid.uuid4().hex
                index = pool.reserve(key, self.path)
                headers = {'Content-Type': 'application/json', 'Idempotency-Key': key}
                if self.headers.get('Authorization'):
                    headers['Authorization'] = self.headers['Authorization']
                req = urllib.request.Request(pool.rows[index]['gateway'] + self.path, data=body, headers=headers)
                try:
                    response = pool.opener.open(req, timeout=900)
                except urllib.error.HTTPError as error:
                    response = error
                with response:
                    raw = response.read()
                    status = response.code
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.send_header('X-AMA-Workflow', pool.rows[index]['workflow'])
                self.send_header('X-AMA-Request-ID', key)
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (RuntimeError, ValueError) as exc:
                self.send(503 if isinstance(exc, RuntimeError) else 400, {'error': str(exc)})
            except OSError as exc:
                # The backend may have generated an answer already. No failover/redraw here.
                self.send(502, {'error': type(exc).__name__, 'message': 'Gateway transport failed; no answer was redrawn'})
            finally:
                if index is not None:
                    pool.release(index)
                capacity.release()

        def log_message(self, *_):
            pass
    class Server(ThreadingHTTPServer):
        request_queue_size = 128
        daemon_threads = True
    Server(('127.0.0.1', config.get('pool_port', 18200)), Handler).serve_forever()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    serve(p.parse_args().config)
