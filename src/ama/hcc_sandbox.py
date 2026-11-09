"""One-case MCP stdio adapter for the existing scientific Docker runtime.

No inference, scoring, agent loop or access to additional datasets. JSON-RPC
newline framing and the MCP tools capability suffice; no third-party SDK needed.
"""
from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from pathlib import Path

from .research.budget import Deadline
from .research.config import ResearchConfig
from .research.runtime import DockerRuntime

TEXT = {'type': 'string'}
TOOLS = [
    {'name': 'sandbox_read_file', 'description': 'Read a bounded UTF-8 slice under /input or /work; large matrices must be processed by sandbox_exec.',
     'inputSchema': {'type': 'object', 'properties': {'path': TEXT, 'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 65536}}, 'required': ['path'], 'additionalProperties': False}},
    {'name': 'sandbox_write_file', 'description': 'Write UTF-8 text under /work. Input files are read-only.',
     'inputSchema': {'type': 'object', 'properties': {'path': TEXT, 'text': TEXT}, 'required': ['path', 'text'], 'additionalProperties': False}},
    {'name': 'sandbox_exec', 'description': 'Run a bash command in the isolated scientific environment, starting in /work. R/Python installed; files persist; no network. Counts toward the 24-command budget.',
     'inputSchema': {'type': 'object', 'properties': {'command': TEXT}, 'required': ['command'], 'additionalProperties': False}},
    {'name': 'sandbox_budget', 'description': 'Get actual remaining compute commands and active wall time.',
     'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False}},
]


class Adapter:
    def __init__(self, config, root, deadline, runtime_factory=DockerRuntime):
        self.config, self.root, self.deadline = config, Path(root), deadline
        self.events = self.root / 'events.jsonl'
        self.runtime = runtime_factory(config, self.root, deadline, self.event)
        self.lock = threading.Lock()

    def event(self, kind, **fields):
        with self.events.open('a') as stream:
            stream.write(json.dumps({'kind': kind, 'recorded_at': time.time(), **fields}, allow_nan=False) + '\n')

    def budget(self):
        return {'executions_used': self.runtime.commands, 'executions_limit': self.config.exec_calls,
                'executions_remaining': max(0, self.config.exec_calls - self.runtime.commands),
                'active_seconds_remaining': max(0, self.deadline.end - self.deadline.reserve - time.monotonic()),
                'command_seconds_limit': self.config.command_seconds, 'cleanup_seconds': self.deadline.reserve}

    def start(self):
        # Written before startup so an interrupted controller can remove only
        # this attempt's resources, never containers belonging to another run.
        (self.root / 'docker-ownership.json').write_text(json.dumps({
            'container': self.runtime.name, 'network': self.runtime.network,
            'firewall': self.runtime.firewall_name}))
        self.runtime.start()
        self.event('adapter_ready')

    def invoke(self, name, arguments):
        with self.lock:
            if name not in {t['name'] for t in TOOLS}:
                raise ValueError('unknown tool')
            self.deadline.remaining()
            fn = {'sandbox_read_file': self.runtime.read, 'sandbox_write_file': self.runtime.write,
                  'sandbox_exec': self.runtime.execute, 'sandbox_budget': self.budget}[name]
            result = fn(**arguments)
            return {'result': result, 'budget': self.budget()}

    def close(self):
        self.runtime.close()


def serve(adapter, input_stream, output_stream):
    """A deliberately small, serial MCP server with no client-initiated paths."""
    for line in input_stream:
        try:
            request = json.loads(line)
            if 'id' not in request:
                continue
            method, params = request.get('method'), request.get('params', {})
            if method == 'initialize':
                result = {'protocolVersion': params.get('protocolVersion', '2024-11-05'),
                          'capabilities': {'tools': {}},
                          'serverInfo': {'name': 'ama-hcc-scientific-sandbox', 'version': '1.0.0'}}
            elif method == 'ping':
                result = {}
            elif method == 'tools/list':
                result = {'tools': TOOLS}
            elif method == 'resources/list':
                result = {'resources': []}
            elif method == 'resources/templates/list':
                result = {'resourceTemplates': []}
            elif method == 'prompts/list':
                result = {'prompts': []}
            elif method == 'tools/call':
                try:
                    value = adapter.invoke(params['name'], params.get('arguments', {}))
                    result = {'content': [{'type': 'text', 'text': json.dumps(value, ensure_ascii=False, allow_nan=False)}], 'isError': False}
                except Exception as exc:
                    result = {'content': [{'type': 'text', 'text': json.dumps({'error': type(exc).__name__, 'message': str(exc), 'budget': adapter.budget()})}], 'isError': True}
            else:
                output_stream.write(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'error': {'code': -32601, 'message': 'Method not found'}}) + '\n')
                output_stream.flush()
                continue
            response = {'jsonrpc': '2.0', 'id': request['id'], 'result': result}
        except (ValueError, KeyError, TypeError) as exc:
            response = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': type(exc).__name__}}
        output_stream.write(json.dumps(response, ensure_ascii=False, allow_nan=False) + '\n')
        output_stream.flush()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--expires-at', type=float, required=True)
    args = parser.parse_args(argv)
    config = ResearchConfig.load(args.config)
    deadline = Deadline(max(0, args.expires_at - time.time()), config.cleanup_seconds)
    adapter = Adapter(config, args.root, deadline)
    def stop(*unused):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    timer = threading.Timer(max(0.01, deadline.end - time.monotonic()), lambda: adapter.close())
    timer.daemon = True
    try:
        adapter.start()
        timer.start()
        serve(adapter, sys.stdin, sys.stdout)
    except KeyboardInterrupt:
        pass
    finally:
        timer.cancel()
        adapter.close()


if __name__ == '__main__':
    main()
