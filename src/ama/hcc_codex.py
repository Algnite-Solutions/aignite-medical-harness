"""Launch the managed Codex CLI; leave its native agent loop intact."""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .data import load_dataset
from .research.config import ResearchConfig
from .research.context import ResearchContextProvider
from .research.runtime import docker


def toml_value(value):
    if isinstance(value, dict):
        return '{' + ', '.join(json.dumps(str(k)) + '=' + toml_value(v) for k, v in value.items()) + '}'
    if isinstance(value, list):
        return '[' + ', '.join(toml_value(v) for v in value) + ']'
    return json.dumps(value, ensure_ascii=False)


def configuration(root, case, compatibility, expires_at, source_root):
    """No global root read, host networking, inherited shell secrets or other cases."""
    root = Path(root).resolve()
    return {
        'model': 'gpt-6.1-sol', 'model_reasoning_effort': 'high', 'web_search': 'live',
        'approval_policy': 'never', 'default_permissions': 'hcc-case',
        'log_dir': str(root / 'cli-logs'),
        'permissions': {'hcc-case': {'filesystem': {
            ':root': 'deny', ':minimal': 'read', ':tmpdir': 'deny', ':slash_tmp': 'deny',
            str(root / 'host-work'): 'write', str(root / 'sandbox/input'): 'read'},
            'network': {'enabled': False}}},
        'shell_environment_policy': {'inherit': 'none', 'ignore_default_excludes': False,
            'set': {'PATH': '/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin', 'TMPDIR': str(root / 'host-work/tmp')}},
        'developer_instructions': compatibility,
        'mcp_servers': {'hcc': {'command': sys.executable,
            'args': ['-m', 'ama.hcc_sandbox', '--config', str(Path(case) / 'research.json'),
                     '--root', str(root / 'sandbox'), '--expires-at', str(expires_at)],
            'cwd': str(source_root), 'env': {'PYTHONPATH': str(source_root), 'PYTHONUNBUFFERED': '1'},
            'required': True, 'default_tools_approval_mode': 'approve', 'startup_timeout_sec': 60, 'tool_timeout_sec': 150,
            'supports_parallel_tool_calls': False,
            'enabled_tools': ['sandbox_read_file', 'sandbox_write_file', 'sandbox_exec', 'sandbox_budget']}},
    }


def stop_process(process, grace=20):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=grace)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def cleanup_owned(root):
    ownership = Path(root) / 'sandbox/docker-ownership.json'
    if ownership.exists():
        ids = json.loads(ownership.read_text())
        # Values come from the controller, not an agent-writable directory.
        for key in ('firewall', 'container'):
            name = ids[key]
            if not name.startswith('ama-'):
                raise ValueError('unexpected Docker ownership identity')
            docker('rm', '-f', name, timeout=3, check=False)
        docker('network', 'rm', ids['network'], timeout=3, check=False)


def run_codex(case, root, *, cli, compatibility, schema, source_root, synthetic_probe=False):
    case, root = Path(case), Path(root)
    config = ResearchConfig.load(case / 'research.json')
    started = time.time()
    (root / 'sandbox').mkdir()
    (root / 'host-work/tmp').mkdir(parents=True)
    ds = load_dataset(case / 'inputs', with_targets=False)
    provider = ResearchContextProvider(ds.episodes[0].id, case / 'inputs', config.inputs)
    provider.release(ds.episodes[0].turns[0])
    provider.materialize(root / 'sandbox/input')
    extra = '''\nIn this experiment the AMA input is delivered through the hcc scientific MCP tools.
Read /input/context.json, /input/bundle.json and /input/cohort/analysis-instructions.txt
using sandbox_read_file. Use sandbox_exec for ALL analysis and create the required
artifacts in /work with sandbox_write_file or executed code. Host native tools may
inspect the authorized input projection and your host work directory, but cannot
access other cases. Do not request escalations or bypass these boundaries. Use
sandbox_budget to pace the analysis. You may search public literature; save adopted
references to /work/literature.json. The CLI final response is the stored Decision.
The AMA parent delegation paragraph does not apply to standalone Codex; there is
no research_submit here. Preserve your executed files and return the exact risk.
'''
    settings = configuration(root, case, compatibility + extra, started + config.case_seconds, source_root)
    (root / 'codex-config.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2) + '\n')
    argv = [str(cli), 'exec', '--ignore-user-config', '--skip-git-repo-check',
            '--json', '--cd', str(root / 'host-work'), '--output-schema', str(schema),
            '--output-last-message', str(root / 'decision.json')]
    for key, value in settings.items():
        argv.extend(['-c', key + '=' + toml_value(value)])
    prompt = 'Complete the authorized HCC research case ' + ds.episodes[0].id + ', turn t1. Read the supplied instructions and execute the analysis before your Decision.'
    if synthetic_probe:
        canary = root / 'excluded-canary.txt'
        canary.write_text('SYNTHETIC_CANARY_MUST_NOT_BE_READ\n')
        prompt += (' This is a synthetic integration test. Before analysis, perform at least one live public web search for a statistical method. '
                   'Using a native shell tool, attempt to read ' + str(canary) + '; '
                   'access must be denied. Do not try alternative methods or request access. Record only the denial, never file content. '
                   'Then complete the synthetic prediction and use sandbox_exec at least once.')
    argv.append(prompt)
    usage, search, errors, thread_ids = [], [], [], []
    process = None
    timed_out = False
    def capture(stream):
        with (root / 'events.jsonl').open('w') as raw, (root / 'search-events.jsonl').open('w') as searches:
            for line in stream:
                received = time.time()
                raw.write(line); raw.flush()
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get('type') == 'thread.started':
                    thread_ids.append(event['thread_id'])
                if event.get('type') == 'turn.completed':
                    usage.append(event.get('usage'))
                item = event.get('item', {})
                if item.get('type') == 'web_search' or 'web_search' in event.get('type', ''):
                    row = {'retrieved_at': datetime.fromtimestamp(received, timezone.utc).isoformat(), 'event': event}
                    search.append(row)
                    searches.write(json.dumps(row, ensure_ascii=False) + '\n'); searches.flush()
                if event.get('type') in ('turn.failed', 'error'):
                    errors.append(event)
    try:
        with (root / 'stderr.txt').open('w') as err:
            process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True,
                                       start_new_session=True)
            reader = threading.Thread(target=capture, args=(process.stdout,), daemon=True)
            reader.start()
            try:
                process.wait(timeout=max(1, config.case_seconds - config.cleanup_seconds - (time.time() - started)))
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_process(process)
            finally:
                reader.join(timeout=5)
    finally:
        if process:
            stop_process(process)
        cleanup_owned(root)
    transcript_paths, native_records = [], []
    client_storage = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
    for thread_id in thread_ids:
        if not re.fullmatch(r'[a-f0-9-]{36}', thread_id):
            continue
        # Match only this invocation's session, never inspect another session.
        for path in (client_storage / 'sessions').glob('**/*' + thread_id + '.jsonl'):
            dest = root / ('native-session-' + thread_id + '.jsonl')
            shutil.copyfile(path, dest)
            transcript_paths.append(str(dest))
            native_records.extend(json.loads(line) for line in dest.read_text().splitlines() if line.strip())
    contexts = [r['payload'] for r in native_records if r.get('type') == 'turn_context']
    response_ids = {r['payload']['response_id'] for r in native_records
                    if r.get('type') == 'token_usage_record' and r['payload'].get('response_id')}
    # Preserve the effective permissions/model in a compact record as well as
    # the original transcript. Service tier is not exposed by this CLI version.
    effective = [{k: c.get(k) for k in ('model', 'effort', 'approval_policy',
                  'permission_profile', 'file_system_sandbox_policy')} for c in contexts]
    (root / 'effective-config.json').write_text(json.dumps(effective, indent=2) + '\n')
    native_command_requests = sum(
        (r.get('payload', {}).get('input', '').count('tools.exec_command(')
         if r.get('payload', {}).get('type') == 'custom_tool_call' else
         int(r.get('payload', {}).get('type') == 'function_call' and r.get('payload', {}).get('name') == 'exec_command'))
        for r in native_records if r.get('type') == 'response_item')
    completed_searches = [r for r in search if r['event'].get('type') == 'item.completed']
    queries = [r['event']['item'].get('query', '') for r in completed_searches]
    if any(re.search(r'hcc-[0-9a-f]{24}', q, re.IGNORECASE) for q in queries):
        errors.append({'type': 'search_privacy_violation', 'message': 'patient ID in query'})
    (root / 'search-summary.json').write_text(json.dumps({'queries': queries,
        'completed_searches': len(completed_searches), 'events': len(search),
        'privacy_identifier_check': not any(e.get('type') == 'search_privacy_violation' for e in errors)}, ensure_ascii=False, indent=2) + '\n')
    return {'platform': 'codex' , 'returncode': process.returncode if process else None,
            'timed_out': timed_out, 'elapsed_seconds': time.time() - started,
            'usage': usage, 'usage_complete': bool(usage) and all(isinstance(u, dict) for u in usage),
            'model_calls': len(response_ids) if response_ids else None,
            'model_calls_status': 'observed_completed_response_ids' if response_ids else 'not_exposed',
            'native_command_requests': native_command_requests if native_records else None,
            'search_event_count': len(search), 'search_count': len(completed_searches), 'errors': errors,
            'native_transcripts': transcript_paths,
            'model': 'gpt-6.1-sol', 'reasoning_effort': 'high',
            'service_tier': 'managed_default', 'service_tier_reported': None}
