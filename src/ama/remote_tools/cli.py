"""Explicit tools init/check/serve/probe; never imported by offline regression check."""
from __future__ import annotations

import argparse
import json
import sqlite3
import signal
from pathlib import Path

from pydantic import Field

from .client import ClientConfig, RemoteClient
from .data import InitConfig, RegisteredData, initialize
from .protocol import RemoteError, Strict


class ServeConfig(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-tools-server-v1$')
    data_directory: str
    registration_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    code_version: str = Field(min_length=1)
    environment_id: str = Field(min_length=1)
    token_env: str = Field(pattern=r'^[A-Za-z_][A-Za-z0-9_]*$')
    work_directory: str
    host: str = '127.0.0.1'
    port: int = Field(default=8080, ge=0, le=65535)
    ttl_seconds: float = Field(default=600.0, gt=0)
    max_sessions: int = Field(default=128, gt=0)
    control_directory: str | None = None


class SafeParser(argparse.ArgumentParser):
    def error(self, message):
        raise RemoteError('arguments_invalid')


def main(argv=None):
    server = None
    old_sigterm = None
    try:
        parser = SafeParser(prog='ama tools', description=__doc__)
        sub = parser.add_subparsers(dest='command', required=True, parser_class=SafeParser)
        for name in ('init', 'check', 'serve', 'probe'):
            p = sub.add_parser(name)
            p.add_argument('--config', type=Path, required=True)
        args = parser.parse_args(argv)
        raw = json.loads(args.config.read_text())
        if args.command == 'init':
            result = initialize(InitConfig.model_validate(raw))
        elif args.command == 'probe':
            client = RemoteClient(ClientConfig.model_validate(raw))
            info = client.info()
            try:
                client.request('GET', '/v1/not-a-tool')
            except RemoteError as exc:
                if exc.category != 'endpoint_unknown' or exc.status != 404:
                    raise RemoteError('negative_probe_failed') from None
            else:
                raise RemoteError('negative_probe_failed')
            result = {'stage': 'remote_protocol_probe', 'status': 'ready', 'acceptance': 'not_run',
                      'scope': 'info_and_negative_endpoint', 'protocol': info.protocol,
                      'tool_schema_sha256': info.tool_schema_sha256,
                      'data_version': info.data.version, 'tools': [t.name for t in info.tools]}
        else:
            config = ServeConfig.model_validate(raw)
            data = RegisteredData(config.data_directory, config.registration_sha256)
            if args.command == 'check':
                result = {'stage': 'tools_registration_check', 'status': 'ready', 'acceptance': 'not_run',
                          'data_version': data.registration.data_version,
                          'episodes': data.registration.episodes, 'turns': data.registration.turns}
            else:
                from .service import ToolService, ToolsHTTPServer
                service = ToolService(data, code_version=config.code_version, environment_id=config.environment_id,
                    token_env=config.token_env, work_directory=config.work_directory,
                    ttl_seconds=config.ttl_seconds, max_sessions=config.max_sessions,
                    control_directory=config.control_directory)
                try:
                    server = ToolsHTTPServer((config.host, config.port), service)
                except BaseException:
                    service.close()
                    raise
                print(json.dumps({'stage': 'tools_service', 'status': 'listening', 'acceptance': 'not_run'}), flush=True)
                # Docker stop sends SIGTERM. Exit through finally so active sessions close.
                # Signal handlers can only be installed on the main Python thread.
                import threading
                if threading.current_thread() is threading.main_thread():
                    def stop_service(signum, frame):
                        raise KeyboardInterrupt()
                    old_sigterm = signal.signal(signal.SIGTERM, stop_service)
                server.serve_forever(poll_interval=0.5)
                return 0
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except KeyboardInterrupt:
        return 130
    except RemoteError as exc:
        category = exc.category
    except (OSError, ValueError, TypeError, KeyError, ImportError, sqlite3.Error):
        category = 'tools_configuration_or_data_invalid'
    finally:
        if old_sigterm is not None:
            signal.signal(signal.SIGTERM, old_sigterm)
        if server is not None:
            server.server_close()
            if server.service.cleanup_failures:
                print(json.dumps({'stage': 'tools_shutdown', 'status': 'error',
                                  'category': 'session_cleanup_failed',
                                  'cleanup_failures': server.service.cleanup_failures}))
    print(json.dumps({'stage': 'tools_preparation', 'status': 'blocked', 'acceptance': 'not_run',
                      'category': category}))
    return 2
