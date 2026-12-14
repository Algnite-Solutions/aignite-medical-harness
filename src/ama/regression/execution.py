"""Explicit container-isolated run → eval acceptance, with public aggregate reports.

The host coordinates inputs; only the score container receives references. Raw
records and command diagnostics stay in the private output directory.
"""
from __future__ import annotations

import json
from copy import deepcopy
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.request
import urllib.error
from uuid import uuid4
from typing import Literal
import xml.etree.ElementTree as ET

from pydantic import Field

from ..container_images import read_release, inspect_image
from ..recorder import write_json
from .config import Budget, ModelCapabilities, REGISTRY, RegressionError, Site, Strict
from .inference import capability_issues, inference_identity, resolve_inference
from .inputs import BASE_FILES, canonical, digest, no_symlinks, read_json, verify_inputs
from .cli import local_path
from ..recovery_run import RecoveryPolicy


ACCEPTANCE_POLICY = {
    'schema': 'ama-evaluation-completion-v3',
    'environment': 'identity, coverage, transport, budgets, tools, cleanup and scoring',
    'deployment_contract': 'parseable Decision, valid released citations or legitimate abstention, and summary',
    'model_output_diagnostics': 'strict formatting, parser-repaired wrappers and task-answer scoring do not gate',
    'clinical_scores': 'reported without pass thresholds',
    'cancellation': 'explicit cancellation or budget exhaustion cannot be accepted, including historical reassessment',
}
ACCEPTANCE_POLICY_SHA256 = canonical(ACCEPTANCE_POLICY)
STOPPED_CATEGORIES = {'cancelled', 'run_budget_exhausted', 'cancelled_or_budget'}


def failure_category(exc, default):
    if isinstance(exc, urllib.error.HTTPError):
        return 'model_inventory_rate_limited' if exc.code == 429 else 'model_inventory_http_error'
    category = getattr(exc, 'category', None)
    return category if isinstance(category, str) and re.fullmatch('[a-z][a-z0-9_]{0,95}', category) else default


class ExecutionConfig(Strict):
    tool_probe_timeout_seconds: float = Field(default=60.0, gt=0, le=600)
    schema_name: str = Field(alias='schema', pattern='^ama-regression-execution-v1$')
    model: str
    model_config_file: str
    thinking_adapter: Literal['qwen_chat_template', 'discovery_sage_chat_template'] | None = None
    model_capabilities: ModelCapabilities | None = None
    release_manifest: str
    release_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    tools_release_manifest: str | None = None
    tools_release_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    platform: str = Field(pattern=r'^linux/(arm64|amd64)$')
    source_directory: str
    concurrency: int = Field(default=1, ge=1, le=128)
    budgets: dict[str, dict[str, Budget]]
    sample_measurement: str | None = None
    remote_tools: str | None = None
    candidate_manifest: str | None = None
    recovery: RecoveryPolicy | None = None
    resume_runs: dict[str, list[str]] = Field(default_factory=dict)
    model_inventory_policy: Literal['required', 'allow_unsupported_with_capability_evidence'] = 'required'
    model_inventory_capability_evidence: str | None = None
    model_inventory_capability_evidence_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')


def fetch_model_inventory(request, *, config, model, runtime_base):
    """Keep strict listing by default; explicitly document completion-only APIs."""
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            available = json.load(response)
    except urllib.error.HTTPError as exc:
        if (exc.code not in {404, 405}
                or config.model_inventory_policy != 'allow_unsupported_with_capability_evidence'):
            raise
        if not config.model_inventory_capability_evidence or not config.model_inventory_capability_evidence_sha256:
            raise RegressionError('model_inventory_capability_evidence_required') from None
        evidence_path = local_path(config.model_inventory_capability_evidence, runtime_base)
        if digest(evidence_path) != config.model_inventory_capability_evidence_sha256:
            raise RegressionError('model_inventory_capability_evidence_drift') from None
        evidence = read_json(evidence_path)
        rows = [r for r in evidence.get('results', []) if r.get('alias') == config.model]
        if (evidence.get('synthetic_only') is not True
                or canonical(evidence.get('model_configs', {}).get(config.model)) != canonical(model)
                or not rows or not all(r.get('answer_matches') is True and r.get('calls')
                    and all(c.get('error') is None for c in r['calls']) for r in rows)):
            raise RegressionError('model_inventory_capability_evidence_invalid') from None
        return {'object': 'unsupported_model_inventory', 'http_status': exc.code,
                'requested_model': model['model'], 'identity_status': 'alias_only_unverified',
                'policy': config.model_inventory_policy,
                'capability_evidence_sha256': config.model_inventory_capability_evidence_sha256,
                'successful_synthetic_cases': len(rows)}
    if model['model'] not in {m.get('id') for m in available.get('data', [])}:
        raise RegressionError('requested_model_unavailable')
    return available


def source_identity(root):
    root = Path(root)
    files = {}
    for path in sorted(root.rglob('*')):
        if '__pycache__' in path.parts or path.suffix == '.pyc' or not path.is_file():
            continue
        no_symlinks(path)
        files[str(path.relative_to(root))] = digest(path)
    if 'ama/runner.py' not in files or 'ama/regression/execution.py' not in files:
        raise RegressionError('harness_source_invalid')
    return {'sha256': canonical(files), 'files': files}


def score_lock(scope, *, name, suite, base):
    directory = local_path(scope.evaluation.directory, base)
    path = directory / 'scoring-lock.json'
    no_symlinks(path)
    if digest(path) != scope.evaluation.lock_sha256:
        raise RegressionError('scoring_lock_drift')
    lock = read_json(path)
    if any(lock.get(k) != v for k, v in {
        'schema': 'ama-regression-scoring-v1', 'benchmark': name, 'suite': suite,
        'version': scope.version, 'scorer': scope.scorer,
        'input_lock_sha256': scope.inputs.lock_sha256}.items()):
        raise RegressionError('scoring_lock_scope_mismatch')
    if set(lock.get('files', {})) != {'targets.jsonl', 'eval.json'}:
        raise RegressionError('scoring_resource_invalid')
    for filename, configured in [('targets.jsonl', scope.evaluation.targets_file),
                                 ('eval.json', scope.evaluation.rules_file)]:
        resource = local_path(configured, base)
        no_symlinks(resource)
        if resource.name != filename or digest(resource) != lock['files'][filename]:
            raise RegressionError('scoring_content_drift')
    tool_files = lock.get('tool_files', {})
    expected_tools = set(REGISTRY[name].tool_files) if name == 'medagentbench' else set()
    if set(tool_files) != expected_tools:
        raise RegressionError('scoring_tool_resources_invalid')
    if tool_files:
        if (scope.tool_data is None or not scope.tool_data.resource_root
                or canonical(tool_files) != scope.tool_data.data_sha256):
            raise RegressionError('scoring_tool_resources_invalid')
        root = local_path(scope.tool_data.resource_root, base)
        for filename, sha in tool_files.items():
            resource = root / filename
            no_symlinks(resource)
            if digest(resource) != sha:
                raise RegressionError('scoring_tool_content_drift')
    return lock


def scoring_tool_resources(scope, scoring, base):
    return {filename: local_path(scope.tool_data.resource_root, base) / filename
            for filename in scoring.get('tool_files', {})}


def project_targets(scope, input_lock, scoring, destination, *, base):
    """Project frozen references after inference; never mount this into infer.

    A source reference file may cover all source splits. The prepared scope binds
    the semantic hash of exactly its selected records, in original cohort order.
    """
    from ..data import TargetRecord
    selected = {}
    expected = set(input_lock.episode_ids)
    with local_path(scope.evaluation.targets_file, base).open() as stream:
        for line in stream:
            if not line.strip():
                continue
            value = json.loads(line)
            if value.get('id') not in expected:
                continue
            record = TargetRecord.model_validate(value)
            if record.id in selected:
                raise RegressionError('selected_targets_duplicate')
            selected[record.id] = record
    if set(selected) != expected:
        raise RegressionError('selected_targets_incomplete')
    rows = [selected[eid].model_dump(mode='json') for eid in input_lock.episode_ids]
    if canonical(rows) != scoring.get('selected_targets_sha256'):
        raise RegressionError('selected_targets_identity_mismatch')
    destination.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    destination.chmod(0o444)
    return destination


def numeric_summary(value):
    """Allow only numeric/bool/null leaves; no arbitrary output text or IDs."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, dict):
        return {k: numeric_summary(v) for k, v in value.items()
                if re.fullmatch(r'[a-z][a-z0-9_]*', k)
                and (v is None or isinstance(v, (dict, bool, int, float)))}
    return None


def terminal_output_diagnostics(rows, calls):
    """Attribute failures to each stage's terminal call, never another stage.

    Historical termination labels are unchanged. Missing response metadata cannot
    establish whether a missing Decision exhausted its output budget.
    """
    by_stage = {}
    for call in calls:
        by_stage[(call.get('episode_id'), call.get('turn_id'))] = call
    counts = dict.fromkeys(('empty_final_text_turns', 'missing_decision_length_turns',
        'missing_decision_stop_turns', 'missing_decision_unknown_finish_turns',
        'attributed_model_output_error_turns'), 0)
    for row in rows:
        if row.get('decision') is not None or row.get('termination') not in {'invalid_decision', 'api_error'}:
            continue
        call = by_stage.get((row.get('episode_id'), row.get('turn_id')))
        if not call or call.get('error'):
            continue
        metadata = call.get('response_metadata') or {}
        # A tool response is not a final answer; call-limit/tool failures cannot
        # be blamed on a missing final text field in that response.
        if metadata.get('tool_call_count', 0) or metadata.get('finish_reason') == 'tool_calls':
            continue
        explicit_empty_error = (row.get('termination') == 'api_error' and
            'final reply must contain text' in (row.get('error') or ''))
        if row.get('termination') == 'api_error' and not explicit_empty_error:
            continue
        counts['attributed_model_output_error_turns'] += row.get('termination') == 'api_error'
        counts['empty_final_text_turns'] += (metadata.get('text_content_present') is False or explicit_empty_error)
        finish = metadata.get('finish_reason')
        key = ('missing_decision_length_turns' if finish == 'length' else
               'missing_decision_stop_turns' if finish == 'stop' else
               'missing_decision_unknown_finish_turns')
        counts[key] += 1
    return counts


def turn_processed(row, events):
    terminal = [e for e in events if e.get('kind') == 'model_call' and
                (e.get('episode_id'), e.get('turn_id')) == (row.get('episode_id'), row.get('turn_id'))]
    if row.get('termination') == 'completed':
        return bool(terminal) and not terminal[-1].get('error')
    if row.get('termination') not in {'invalid_decision', 'api_error'} or not terminal:
        return False
    call = terminal[-1]
    metadata = call.get('response_metadata') or {}
    if call.get('error') or metadata.get('finish_reason') not in {'stop', 'length'} or metadata.get('tool_call_count', 0):
        return False
    return row.get('termination') == 'invalid_decision' or 'final reply must contain text' in (row.get('error') or '')


def assess_run(run, lock):
    manifest = read_json(run / 'manifest.json')
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines() if x]
    events = [json.loads(x) for x in (run / 'diagnostics.jsonl').read_text().splitlines() if x]
    expected = {(eid, tid) for eid, tids in lock.expected_turns.items() for tid in tids}
    actual = [(r.get('episode_id'), r.get('turn_id')) for r in rows]
    checks = {'cohort_complete': set(actual) == expected and len(actual) == len(expected),
              'manifest_episode_order_matches': manifest.get('episode_ids') == lock.episode_ids,
              'manifest_cohort_matches': manifest.get('expected_turns') == lock.expected_turns,
              'execution_completed': manifest.get('termination') in {'completed', 'completed_with_errors'},
              'all_turns_processed': all(turn_processed(r, events) for r in rows),
              'tools_and_cleanup_ok': manifest.get('tool_status', 'ok') == 'ok' and not any(
                  e.get('kind') in {'tool_call', 'remote_cleanup', 'remote_call'} and e.get('status') in {'error', 'partial'}
                  for e in events)}
    output_checks = {
              'all_decisions_present': len(rows) == len(expected) and all(r.get('decision') is not None for r in rows),
              'strict_output_compliance': all(r.get('output_validation', {}).get('strict_compliance') is True for r in rows),
              'citations_valid': all(r.get('output_validation', {}).get('citations') == 'valid' or
                  (r.get('decision') is not None and r['decision'].get('answer') is None
                   and r['decision'].get('citations') == []) for r in rows),
              'summaries_present': all(r.get('output_validation', {}).get('summary_present') is True for r in rows)}
    calls = [e for e in events if e.get('kind') == 'model_call']
    checks['model_transport_ok'] = not any(c.get('error') for c in calls)
    checks['model_call_accounting'] = len(calls) == sum(r.get('model_calls', 0) for r in rows)
    checks['calls_within_limit'] = all(r.get('model_calls', 0) <= manifest['max_calls'] *
        manifest.get('recovery_policy', {}).get('max_episode_attempts', 1) for r in rows)
    from .reporting import request_metrics
    request_stats = request_metrics(calls, rows, len(expected))
    usage = request_stats['usage']
    durations = sorted(e.get('duration_ms', 0) / 1000 for e in calls)
    def repaired(row):
        validation = row.get('output_validation', {})
        if manifest.get('output_contract_version') == 3:
            return validation.get('format') in {'embedded', 'answer_only'} or bool(validation.get('recovered_fields'))
        return validation.get('strict_compliance') is not True
    return {'checks': checks, 'output_checks': output_checks,
            'output_contract_version': manifest.get('output_contract_version'),
            'output_protocol': manifest.get('output_protocol'),
            'output_diagnostics': {'parsed_decisions': sum(r.get('decision') is not None for r in rows),
                'strict_decisions': sum(r.get('output_validation', {}).get('strict_compliance') is True for r in rows),
                'parser_recovered_decisions': sum(r.get('decision') is not None and repaired(r) for r in rows),
                'legacy_turn_ids_supplied': sum(bool(r.get('output_validation', {}).get('supplied_legacy_turn_ids')) for r in rows),
                'unrecoverable_decisions': sum(r.get('termination') == 'invalid_decision' for r in rows),
                'missing_decisions': sum(r.get('decision') is None for r in rows),
                'not_executed_turns': sum(r.get('termination') == 'not_executed' for r in rows),
                'model_error_turns': sum(r.get('termination') in {'api_error', 'error', 'call_limit'} for r in rows),
                'length_finish_calls': sum((c.get('response_metadata') or {}).get('finish_reason') == 'length' for c in calls),
                'transport_error_calls': sum(bool(c.get('error')) for c in calls),
                **terminal_output_diagnostics(rows, calls),
                'valid_citations': sum(r.get('output_validation', {}).get('citations') == 'valid' for r in rows),
                'valid_abstentions': sum(r.get('decision') is not None and r['decision'].get('answer') is None
                    and r['decision'].get('citations') == [] for r in rows),
                'acceptable_citations': sum(r.get('output_validation', {}).get('citations') == 'valid' or
                    (r.get('decision') is not None and r['decision'].get('answer') is None
                     and r['decision'].get('citations') == []) for r in rows),
                'summaries_present': sum(r.get('output_validation', {}).get('summary_present') is True for r in rows)},
            'recovery_summary': {k: manifest.get(k) for k in
                ('first_attempt_completed_episodes', 'recovered_episodes', 'imported_model_calls',
                 'rate_limit_recoveries', 'total_episode_attempts')},
            'stopping_category': manifest.get('stopping_category'),
            'expected_episodes': len(lock.episode_ids),
            'expected_turns': len(expected), 'observed_turns': len(rows),
            'completed_turns': sum(r.get('termination') == 'completed' for r in rows),
            'model_calls': len(calls), 'failed_model_calls': sum(bool(c.get('error')) for c in calls),
            'http_429': sum(e.get('http_status') == 429 for e in calls), 'usage': usage,
            'performance': request_stats['performance'],
            'request_p50_seconds': durations[len(durations) // 2] if durations else None,
            'request_p95_seconds': durations[min(len(durations) - 1, int(len(durations) * .95))] if durations else None,
            'output_issues': sum(not r.get('output_validation', {}).get('strict_compliance') for r in rows)}


def classify_scored_run(row, aggregate):
    # Older schedulers could leave termination=completed after cancellation of
    # the final in-flight request. Explicit stop evidence overrides that label.
    row['checks']['no_explicit_stop'] = row.get('stopping_category') not in STOPPED_CATEGORIES
    row['checks']['inference_exit_valid'] = row.get('inference_exit_code') in {0, 1}
    row['checks']['scoring_completed'] = row.get('scoring_exit_code') == 0
    row['output_checks']['task_answer_valid'] = task_answer_valid(row['benchmark'], aggregate)
    row['contract_checks'] = {key: row['output_checks'][key]
        for key in ('all_decisions_present', 'citations_valid', 'summaries_present')}
    row['eventual_clinical_scores_valid_for_comparison'] = (
        row['checks'].get('original_status_not_cancelled', True)
        and all(row['checks'].get(k, False) for k in
            ('cohort_complete', 'all_turns_processed', 'scoring_completed', 'tools_and_cleanup_ok', 'no_explicit_stop')))
    environment_passed, contract_passed = all(row['checks'].values()), all(row['contract_checks'].values())
    passed = environment_passed
    row['deployment_eligible'] = environment_passed and contract_passed
    category = 'accepted' if passed else 'decision_contract_invalid' if environment_passed else 'environment_failure'
    if not passed:
        diagnostics = row.get('output_diagnostics', {})
        infrastructure_ok = all(value for key, value in row['checks'].items()
            if key not in {'all_turns_processed', 'inference_exit_valid'})
        # Refine diagnosis only; all original acceptance checks remain binding.
        if row.get('http_429'):
            category = 'provider_rate_limited'
        elif row.get('stopping_category') in STOPPED_CATEGORIES:
            category = row['stopping_category']
        elif row['checks'].get('original_status_not_cancelled') is False:
            category = 'cancelled'
        elif (infrastructure_ok and not diagnostics.get('not_executed_turns')
              and diagnostics.get('model_error_turns', 0) ==
                  diagnostics.get('attributed_model_output_error_turns', 0)):
            truncated = diagnostics.get('missing_decision_length_turns', 0)
            invalid = diagnostics.get('missing_decision_stop_turns', 0)
            unknown = diagnostics.get('missing_decision_unknown_finish_turns', 0)
            if unknown:
                # Legacy parser failures retain their established contract label;
                # counters explicitly say the finish cause is unavailable.
                category = 'decision_contract_invalid' if environment_passed else 'model_output_unknown'
            elif truncated and invalid:
                category = 'model_output_mixed'
            elif truncated:
                category = 'model_output_truncated'
            elif invalid:
                category = 'model_output_invalid'
    row.update(status='passed' if passed else 'failed',
               category=category,
               environment_status='passed' if environment_passed else 'failed',
               contract_status='passed' if contract_passed else 'failed',
               clinical_scores_valid_for_comparison=environment_passed,
               output_status='passed' if all(row['output_checks'].values()) else 'issues_reported')


def container_command(*, image, platform, name, source, inputs, artifacts, runs,
                      model_file=None, key_env=None, score_resources=None, remote_tools=None, recovery_file=None, resume_runs=()):
    command = ['docker', 'run', '--rm', '--pull', 'never', '--name', name,
               '--platform', platform, '--user', '10001:10001', '--read-only', '--init',
               '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
               '--pids-limit', '256', '--memory', '4g', '--cpus', '4',
               '--stop-timeout', '35', '--workdir', '/work',
               '--tmpfs', '/tmp:rw,noexec,nosuid,size=64m,uid=10001,gid=10001,mode=0700',
               '--env', 'PYTHONPATH=/operator']
    if score_resources is not None:
        command += ['--network', 'none']
        if 'judge-replies.json' in score_resources:
            command += ['--entrypoint', 'python']
    elif key_env:
        command += ['--env', key_env]
    mounts = [(Path(source), '/operator', True), (Path(runs), '/runs', False)]
    mounts += [(Path(inputs) / filename, '/dataset/' + filename, True) for filename in sorted(BASE_FILES)]
    mounts.append((Path(artifacts), '/dataset/artifacts', True))
    if recovery_file:
        mounts.append((Path(recovery_file), '/config/recovery.json', True))
    mounts += [(Path(path), '/resume/' + str(i), True) for i, path in enumerate(resume_runs)]
    if model_file:
        mounts.append((Path(model_file), '/config/ama.json', True))
    if score_resources:
        mounts += [(Path(value), '/dataset/' + filename, True) for filename, value in score_resources.items()]
    if remote_tools:
        path, token_env = remote_tools
        mounts.append((Path(path), '/config/tools.json', True))
        command += ['--env', token_env]
    for path, target, readonly in mounts:
        if not path.is_absolute() or ',' in str(path):
            raise RegressionError('container_mount_invalid')
        command += ['--mount', f'type=bind,source={path},target={target}' + (',readonly' if readonly else '')]
    return command + [image]


def run_container(command, private, name, *, timeout, progress=None):
    """Keep command output private; cancel the owned container and persist records."""
    with (private / (name + '.stdout')).open('wb') as stdout, (private / (name + '.stderr')).open('wb') as stderr:
        process = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        try:
            return process.wait(timeout=timeout)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            notify_progress(progress, 'cleanup')
            # SIGINT reaches Python's standard run loop, including worker cleanup.
            subprocess.run(['docker', 'kill', '--signal', 'SIGINT', name], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=10, check=False)
            try:
                process.wait(timeout=70)
            except subprocess.TimeoutExpired:
                subprocess.run(['docker', 'stop', '--time', '35', name], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=45, check=False)
                process.wait(timeout=10)
            raise


def compare(current, baseline):
    from .reporting import compare_row
    by_name = {row['benchmark']: row for row in baseline.get('benchmarks', [])}
    results = []
    for row in current['benchmarks']:
        reason = compare_row(row, by_name.get(row['benchmark'], {'benchmark': row['benchmark']}))
        results.append({'benchmark': row['benchmark'], 'comparable': reason is None,
                        'reason': reason or 'comparison_identity_matches'})
    return {'baseline_suite_matches': current['suite'] == baseline.get('suite'), 'benchmarks': results}


def write_reports(output, report):
    write_json(output / 'report.json', report)
    suite = ET.Element('testsuite', name='ama-regression-' + report['suite'],
                       tests=str(len(report['benchmarks'])))
    failures = 0
    for row in report['benchmarks']:
        case = ET.SubElement(suite, 'testcase', classname='ama.regression', name=row['benchmark'])
        properties = ET.SubElement(case, 'properties')
        for key, value in row.get('checks', {}).items():
            ET.SubElement(properties, 'property', name=key, value=str(value).lower())
        for key, value in row.get('contract_checks', {}).items():
            ET.SubElement(properties, 'property', name='decision_contract.' + key, value=str(value).lower())
        for key, value in row.get('output_checks', {}).items():
            ET.SubElement(properties, 'property', name='output_diagnostic.' + key, value=str(value).lower())
        if row['status'] != 'passed':
            failures += 1
            ET.SubElement(case, 'failure', type=row['status'], message=row.get('category', 'acceptance_failed'))
    suite.set('failures', str(failures))
    ET.ElementTree(suite).write(output / 'junit.xml', encoding='utf-8', xml_declaration=True)
    lines = [f"AMA {report['suite']} / {report['model']}: {report['status']}", '',
             '| Task | Status | Completed / expected turns | Calls | Seconds |', '|---|---|---:|---:|---:|']
    for row in report['benchmarks']:
        lines.append(f"| {row['benchmark']} | {row['status']} | {row.get('completed_turns', 0)} / {row.get('expected_turns', '?')} | {row.get('model_calls', 0)} | {row.get('wall_seconds', 0)} |")
    for row in report['benchmarks']:
        scores = {key: value for key, value in row.get('clinical_scores', {}).items()
                  if key in {'case_mean_score', 'binary_accuracy', 'open_exact_match', 'open_token_f1', 'diagnosis_accuracy'}}
        if scores:
            lines += ['', row['benchmark'] + ' clinical scores: ' + json.dumps(scores, sort_keys=True)]
        if row.get('output_diagnostics'):
            lines += ['', row['benchmark'] + ' model output diagnostics: ' + json.dumps(row['output_diagnostics'], sort_keys=True)]
    if report.get('assessment', {}).get('kind') == 'post_hoc_no_model_calls':
        lines += ['', 'Post-hoc reassessment of retained records; new model calls: 0. Original reports remain unchanged.']
    lines += ['', 'Model output quality and medical scores are reported; reliable evaluation completion gates CI. Deployment separately requires the Decision contract.',
              'Incomplete, failed and cancelled tasks do not pass. Raw records remain private.']
    (output / 'summary.md').write_text('\n'.join(lines) + '\n')


def resolve_tools_release(config, runtime_base, harness_release):
    """Optional independent tool pin; legacy configurations keep one release."""
    if bool(config.tools_release_manifest) != bool(config.tools_release_sha256):
        raise RegressionError('tools_release_pin_incomplete')
    if config.tools_release_manifest:
        return read_release(local_path(config.tools_release_manifest, runtime_base),
            config.tools_release_sha256, verify_archives=True, platform=config.platform)
    return harness_release


def notify_progress(progress, stage, **fields):
    if progress is not None:
        try:
            progress.update(stage, **fields)
        except Exception:
            pass  # Observability cannot change evaluation behavior.


def execute_suite(site_file, execution_file, output, *, suite='sample', concurrency=None, baseline=None, progress=None):
    from .inputs import InputLock
    notify_progress(progress, 'preflight')
    site_file, execution_file, output = Path(site_file).absolute(), Path(execution_file).absolute(), Path(output).absolute()
    config = ExecutionConfig.model_validate(read_json(execution_file))
    site = Site.model_validate(read_json(site_file))
    from .layout import bind_site
    site, base = bind_site(site, site_file.parent, suite)
    runtime_base = execution_file.parent
    concurrency = config.concurrency if concurrency is None else concurrency
    if not 1 <= concurrency <= 128:
        raise RegressionError('concurrency_invalid')
    if config.recovery is not None and concurrency != 1 and not config.recovery.pacing_only:
        raise RegressionError('recovery_requires_concurrency_one')
    if concurrency != 1 and any(config.resume_runs.values()):
        raise RegressionError('concurrent_pacing_does_not_support_resume')
    no_symlinks(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = output / 'private'; private.mkdir(mode=0o700)
    report = {'schema': 'ama-regression-acceptance-v1', 'suite': suite, 'model': config.model,
              'status': 'running', 'acceptance': 'not_run', 'concurrency': concurrency,
              'benchmarks': [], 'clinical_score_threshold': None, 'shared_promotion': 'not_requested',
              'acceptance_policy': ACCEPTANCE_POLICY, 'acceptance_policy_sha256': ACCEPTANCE_POLICY_SHA256,
              'disabled_benchmarks': [n for n in REGISTRY if not site.benchmarks.get(n) or not site.benchmarks[n].enabled]}
    write_reports(output, report)
    if not any(entry.enabled for entry in site.benchmarks.values()):
        report.update(status='incomplete', acceptance='not_passed', category='no_enabled_benchmarks', model_calls=0)
        write_reports(output, report)
        return report
    cancelled = False
    provider_rate_limited = False
    try:
        source = local_path(config.source_directory, runtime_base).resolve()
        source_id = source_identity(source)
        release_path = local_path(config.release_manifest, runtime_base)
        release = read_release(release_path, config.release_sha256, verify_archives=True, platform=config.platform)
        image = next(i for i in release.images if i.role == 'harness' and i.platform == config.platform)
        inspect_image(image, release)
        models = read_json(local_path(config.model_config_file, runtime_base))['models']
        base_model = models[config.model]
        model = base_model
        resolved_models = {name: resolve_inference(site, name, base_model,
            thinking_adapter=config.thinking_adapter)
            for name, entry in site.benchmarks.items() if entry.enabled}
        model = next(iter(resolved_models.values()))
        # Model validates the options without exposing the resolved key.
        from ..model import Model
        Model(config.model, model)
        key_env = model.get('api_key_env')
        headers = {'Authorization': 'Bearer ' + os.environ[key_env]} if key_env else {}
        request = urllib.request.Request(model['base_url'].rstrip('/') + '/models', headers=headers)
        available = fetch_model_inventory(request, config=config, model=model, runtime_base=runtime_base)
        write_json(private / 'model-inventory.json', available)
        if available.get('object') == 'unsupported_model_inventory':
            report['model_inventory'] = available
        recovery_file = None
        if config.recovery is not None:
            recovery_file = private / 'recovery.json'
            write_json(recovery_file, config.recovery.model_dump()); recovery_file.chmod(0o444)
        report.update(harness={'image_id': image.image_id, 'image_code_sha': release.code_sha,
                               'source_sha256': source_id['sha256'], 'source_overlay': True},
                      release_sha256=config.release_sha256,
                      model_identity={'alias': config.model, 'requested_id': model['model'],
                                      'reproducibility': 'alias_only',
                                      'base_config_sha256': canonical(base_model),
                                      'inference_resolution': 'per_benchmark'})
        git_head = subprocess.run(['git', '-C', str(source.parent), 'rev-parse', 'HEAD'],
                                  capture_output=True, text=True, check=False)
        if git_head.returncode == 0:
            report['harness']['source_git_sha'] = git_head.stdout.strip()
        write_json(private / 'source-identity.json', source_id)
        for name in REGISTRY:
            entry = site.benchmarks.get(name)
            if not entry or not entry.enabled:
                continue
            row = {'benchmark': name, 'status': 'blocked', 'category': 'scope_not_configured'}
            if suite == 'sample':
                row.update(expected_episodes=REGISTRY[name].sample_count, expected_turns=REGISTRY[name].sample_count)
            elif REGISTRY[name].full_count is not None:
                row.update(expected_episodes=REGISTRY[name].full_count, expected_turns=REGISTRY[name].full_count)
            report['benchmarks'].append(row)
            notify_progress(progress, 'preflight', benchmark=name)
            scope = getattr(entry, suite)
            task = runs = lock = started = None
            try:
                if cancelled:
                    raise RegressionError('cancelled')
                if provider_rate_limited:
                    raise RegressionError('provider_rate_limited')
                if scope is None:
                    raise RegressionError('scope_not_configured')
                model = resolved_models[name]
                model_identity = canonical(model)
                if name == 'mimic-cdm':
                    from .open_qa import judge_config
                    judge = judge_config(models)
                issues = capability_issues(name, config.model_capabilities)
                if issues:
                    raise RegressionError(issues[0])
                # A capability-based inventory exception is bound to the actual request,
                # not to a base alias whose generation options may have changed.
                if available.get('object') == 'unsupported_model_inventory':
                    fetch_model_inventory(request, config=config, model=model, runtime_base=runtime_base)
                row['inference'] = inference_identity(model)
                budget = config.budgets.get(suite, {}).get(name)
                if budget is None or budget.max_run_seconds is None:
                    raise RegressionError('explicit_run_budget_required')
                if budget.max_cost_usd is not None:
                    raise RegressionError('cost_budget_pricing_unavailable')
                if suite == 'full':
                    if not config.sample_measurement or budget.evidence != 'measured':
                        raise RegressionError('full_measured_budget_required')
                    sample = read_json(local_path(config.sample_measurement, runtime_base))
                    measured = next((r for r in sample['benchmarks'] if r['benchmark'] == name), {})
                    if (sample.get('suite') != 'sample' or sample.get('model') != config.model
                            or measured.get('identity', {}).get('model_config_sha256',
                                sample.get('model_identity', {}).get('config_sha256')) != model_identity
                            or sample.get('harness', {}).get('source_sha256') != source_id['sha256']
                            or sample.get('release_sha256') != config.release_sha256
                            or measured.get('failed_model_calls', 1) or not measured.get('model_calls')
                            or not measured.get('wall_seconds') or measured.get('status') != 'passed'):
                        raise RegressionError('sample_measurement_not_accepted')
                    estimated = measured['wall_seconds'] / measured['expected_episodes'] * REGISTRY[name].full_count * 1.5
                    if budget.max_run_seconds < estimated:
                        raise RegressionError('full_budget_below_measured_estimate')
                inputs = local_path(scope.inputs.directory, base)
                artifacts = local_path(scope.inputs.artifact_root, base) if scope.inputs.artifact_root else private / 'empty-artifacts'
                if not scope.inputs.artifact_root:
                    artifacts.mkdir(exist_ok=True)
                counts = verify_inputs(inputs, lock_sha256=scope.inputs.lock_sha256, benchmark=name,
                    suite=suite, version=scope.version, scorer=scope.scorer, artifact_root=artifacts if scope.inputs.artifact_root else None)
                lock = InputLock.model_validate(read_json(inputs / 'input-lock.json'))
                remote = None
                candidate_id = None
                if REGISTRY[name].tools:
                    if not config.remote_tools or not config.candidate_manifest:
                        raise RegressionError('candidate_tools_required')
                    from ..remote_tools.client import ClientConfig, RemoteClient
                    client_path = local_path(config.remote_tools, runtime_base)
                    client_config = ClientConfig.model_validate(read_json(client_path))
                    candidate = read_json(local_path(config.candidate_manifest, runtime_base))
                    tools_release_sha256 = config.tools_release_sha256 or config.release_sha256
                    tools_release = resolve_tools_release(config, runtime_base, release)
                    expected_tools = next(i.image_id for i in tools_release.images if i.role == 'tools' and i.platform == config.platform)
                    if (candidate.get('status') != 'ready' or candidate.get('release_sha256') != tools_release_sha256
                            or candidate.get('images', {}).get('tools', {}).get('image_id') != expected_tools
                            or candidate.get('data') != client_config.data.model_dump()
                            or candidate.get('code_sha') != client_config.code_version
                            or candidate.get('code_sha') != tools_release.code_sha
                            or candidate.get('candidate') != client_config.environment_id
                            or candidate.get('tool_schema_sha256') != client_config.tool_schema_sha256
                            or client_config.data.input_lock_sha256 != scope.inputs.lock_sha256
                            or client_config.data.source_lock_sha256 != lock.source_lock_sha256):
                        raise RegressionError('candidate_identity_mismatch')
                    from ..remote_tools.probes import probe_tools
                    from ..deployment import candidate_identity_sha256
                    # Positive coverage uses independent sessions, before any benchmark worker.
                    client = RemoteClient(client_config)
                    row['tool_probe'] = probe_tools(name, client, inputs, lock.episode_ids, private / 'probe-cache',
                        max_seconds=min(config.tool_probe_timeout_seconds, budget.max_run_seconds or 600),
                        trace_file=private / 'tool-probe.json')
                    remote = (client_path, client_config.token_env)
                    candidate_id = candidate_identity_sha256(candidate)
                task = private / name; task.mkdir(mode=0o700)
                model_file = task / 'model.json'
                write_json(model_file, {'models': {config.model: model}})
                model_file.chmod(0o444)
                runs = task / 'runs'; runs.mkdir(mode=0o777); runs.chmod(0o777)
                identity = {'suite': suite, 'benchmark': name, 'input_lock_sha256': scope.inputs.lock_sha256,
                    'scoring_lock_sha256': scope.evaluation.lock_sha256, 'scorer': scope.scorer,
                    'source_sha256': source_id['sha256'], 'image_id': image.image_id,
                    'release_sha256': config.release_sha256, 'model_config_sha256': model_identity,
                    'candidate_manifest_sha256': candidate_id,
                    'max_calls': budget.max_calls_per_turn,
                    'request_timeout_seconds': budget.request_timeout_seconds, 'concurrency': concurrency,
                    'acceptance_policy_sha256': ACCEPTANCE_POLICY_SHA256,
                    'model_inventory_policy': config.model_inventory_policy,
                    'model_inventory_capability_evidence_sha256': config.model_inventory_capability_evidence_sha256,
                    'recovery_policy': config.recovery.model_dump() if config.recovery else None}
                if remote:
                    identity['tool_probe_policy_sha256'] = row['tool_probe']['policy_sha256']
                    identity['tool_probe_timeout_seconds'] = min(config.tool_probe_timeout_seconds, budget.max_run_seconds or 600)
                if name == 'mimic-cdm':
                    identity['judge_config_sha256'] = canonical(judge)
                if remote and config.tools_release_sha256:
                    identity['tools_release_sha256'] = config.tools_release_sha256
                identity['regression_config_version'] = site.schema_name
                from ..decisions import CURRENT_OUTPUT_CONTRACT_VERSION
                identity['output_contract_version'] = CURRENT_OUTPUT_CONTRACT_VERSION
                from .reporting import scorer_identity
                identity['scorer_implementation_sha256'] = scorer_identity(source)
                identity['inference_sha256'] = canonical(row.get('inference', {}))
                row.update(status='running', category='inference', expected_episodes=counts['episodes'],
                           expected_turns=counts['turns'], fingerprint=canonical(identity), identity=identity,
                           budget=budget.model_dump())
                write_reports(output, report)
                stem = 'ama-regression-' + uuid4().hex
                command = container_command(image=image.image_id, platform=config.platform, name=stem,
                    source=source, inputs=inputs, artifacts=artifacts, runs=runs,
                    model_file=model_file, key_env=key_env, remote_tools=remote, recovery_file=recovery_file,
                    resume_runs=[local_path(p, runtime_base) for p in config.resume_runs.get(name, [])])
                command += ['run', '/dataset', '--model', config.model, '--config', '/config/ama.json',
                    '--runs-root', '/runs', '--concurrency', str(concurrency), '--max-calls', str(budget.max_calls_per_turn),
                    '--timeout', str(budget.request_timeout_seconds), '--max-run-seconds', str(budget.max_run_seconds)]
                if recovery_file:
                    command += ['--recovery-config', '/config/recovery.json']
                    for i in range(len(config.resume_runs.get(name, []))):
                        command += ['--resume-run', '/resume/' + str(i)]
                if remote:
                    command += ['--remote-tools', '/config/tools.json']
                notify_progress(progress, 'inference', benchmark=name, total=counts['episodes'],
                                total_turns=counts['turns'], runs=runs)
                started = time.monotonic()
                returncode = run_container(command, task, stem, timeout=budget.max_run_seconds + 100,
                    **({'progress': progress} if progress is not None else {}))
                row.update(wall_seconds=round(time.monotonic() - started, 3), inference_exit_code=returncode)
                found = list(runs.glob('*/manifest.json'))
                if len(found) != 1:
                    raise RegressionError('run_manifest_missing_or_ambiguous')
                run = found[0].parent
                row.update(assess_run(run, lock))
                if row.get('output_protocol') is not None:
                    identity['output_protocol_sha256'] = canonical(row['output_protocol'])
                    row['fingerprint'] = canonical(identity)
                row['checks']['output_contract_matches'] = row['output_contract_version'] == identity['output_contract_version']
                if row['http_429'] and (config.recovery is None or concurrency != 1):
                    provider_rate_limited = True
                row['completed_turns_per_minute'] = round(row['completed_turns'] * 60 / row['wall_seconds'], 3)
                # Scoring resources are accessed only after inference exits.
                notify_progress(progress, 'scoring', benchmark=name)
                scoring_identity = score_lock(scope, name=name, suite=suite, base=base)
                selected_targets = project_targets(scope, lock, scoring_identity,
                                                   task / 'selected-targets.jsonl', base=base)
                score_name = stem + '-score'
                resources = {'targets.jsonl': selected_targets,
                             'eval.json': local_path(scope.evaluation.rules_file, base),
                             **scoring_tool_resources(scope, scoring_identity, base)}
                score_args = ['eval', '/runs/' + run.name]
                if name == 'mimic-cdm':
                    from .open_qa import record_replies
                    replies = task / 'judge-replies.json'
                    row['judge_calls'] = record_replies(
                        run, lock, inputs, resources, judge, replies,
                        timeout=budget.request_timeout_seconds, deadline=started + budget.max_run_seconds)
                    resources['judge-replies.json'] = replies
                    score_args = ['-m', 'ama.regression.open_qa', '/runs/' + run.name]
                scoring = container_command(image=image.image_id, platform=config.platform, name=score_name,
                    source=source, inputs=inputs, artifacts=artifacts, runs=runs,
                    score_resources=resources)
                row['scoring_exit_code'] = run_container(scoring + score_args, task, score_name, timeout=300,
                    **({'progress': progress} if progress is not None else {}))
                if row['scoring_exit_code'] != 0:
                    raise RegressionError('scoring_failed')
                metrics, _ = scoring_report(run, name, counts['turns'])
                if name == 'mimic-cdm':
                    manifest = read_json(run / 'manifest.json')
                    if metrics['run_id'] != manifest['run_id'] or metrics['model'] != manifest['model']:
                        raise RegressionError('scoring_failed')
                row['clinical_scores'] = numeric_summary(metrics['scored']['aggregate'])
                classify_scored_run(row, metrics['scored']['aggregate'])
                if source_identity(source)['sha256'] != source_id['sha256']:
                    raise RegressionError('harness_source_changed_during_run')
            except (KeyboardInterrupt, subprocess.TimeoutExpired):
                notify_progress(progress, 'cleanup', benchmark=name)
                cancelled = True
                row.update(status='cancelled', category='cancelled_or_budget')
                if runs is not None:
                    found = list(runs.glob('*/manifest.json'))
                    if len(found) == 1 and lock is not None:
                        row.update(assess_run(found[0].parent, lock))
                if started is not None:
                    row['wall_seconds'] = round(time.monotonic() - started, 3)
            except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
                category = failure_category(exc, 'execution_failed')
                row.update(status='cancelled' if category == 'cancelled' else
                           'blocked' if row['status'] == 'blocked' else 'failed', category=category)
            write_reports(output, report)
    except (KeyboardInterrupt, subprocess.TimeoutExpired):
        cancelled = True
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report['category'] = failure_category(exc, 'execution_setup_failed')
    finally:
        notify_progress(progress, 'cleanup')
        # Every enabled task remains represented even if setup/cancellation failed.
        recorded = {r['benchmark'] for r in report['benchmarks']}
        for name, entry in site.benchmarks.items():
            if entry.enabled and name not in recorded:
                report['benchmarks'].append({'benchmark': name, 'status': 'cancelled' if cancelled else 'blocked',
                                             'category': 'cancelled' if cancelled else report.get('category', 'not_executed')})
        passed = bool(report['benchmarks']) and all(r['status'] == 'passed' for r in report['benchmarks'])
        report.update(status='passed' if passed else 'cancelled' if cancelled else 'incomplete',
                      acceptance='passed' if passed else 'not_passed',
                      model_calls=sum(r.get('model_calls', 0) for r in report['benchmarks']),
                      deployment_eligible=passed and all(r.get('deployment_eligible') is True for r in report['benchmarks']))
        if baseline:
            report['comparison'] = compare(report, read_json(baseline))
        write_reports(output, report)
    return report


def scoring_report(run, name, expected):
    """Normalize the single OpenQA assessment for regression acceptance and reassessment."""
    if name != 'mimic-cdm':
        no_symlinks(run / 'metrics.json')
        return read_json(run / 'metrics.json'), Path('metrics.json')
    paths = list((run / 'evaluations').glob('*/metrics.json'))
    if len(paths) != 1:
        raise RegressionError('scoring_failed')
    path, = paths
    no_symlinks(path)
    report = read_json(path)
    answer = report['dimensions']['answer']
    metrics = answer['aggregate']['open_qa']
    if (report['status'] != 'completed' or answer['status'] != 'completed'
            or report['evaluation_id'] != path.parent.name or set(answer['aggregate']) != {'open_qa'}
            or metrics['judge_prompt'] != 'rubric' or metrics['judge_errors']
            or metrics['expected'] != expected or metrics['coverage']['num'] != expected
            or metrics['coverage']['den'] != expected or metrics['score']['den'] != expected):
        raise RegressionError('scoring_failed')
    aggregate = {'open_qa_score': metrics['score'], 'judge_parse_rate': metrics['judge_parse_rate'],
                 'valid_answer_rate': metrics['valid_answer_rate'], 'verdict_counts': metrics['verdict_counts']}
    return {**report, 'scorer': 'open_qa', 'scored': {'aggregate': aggregate}}, path.relative_to(run)


def task_answer_valid(name, aggregate):
    if name == 'mimic-cdm':
        return aggregate.get('valid_answer_rate', {}).get('value') == 1
    if name == 'mimic-cxr':
        return aggregate.get('submission_format_valid') is True
    if name == 'pathvqa':
        return aggregate.get('valid_answer_rate') == 1 and aggregate.get('binary_valid_choice_rate') == 1
    return True


def reassess_report(site_file, report_file, output):
    """Apply the explicit environment policy to retained records, without inference.

    Original inference identity and files remain immutable. Assessment source,
    policy and exact consumed record hashes are fingerprinted separately.
    """
    from .inputs import InputLock
    site_file, report_file, output = map(lambda p: Path(p).absolute(), (site_file, report_file, output))
    for path in (site_file, report_file, output):
        no_symlinks(path)
    if report_file.parent in output.parents or output in report_file.parent.parents:
        raise RegressionError('assessment_output_overlaps_original')
    site = Site.model_validate(read_json(site_file))
    original = read_json(report_file)
    if original.get('schema') != 'ama-regression-acceptance-v1' or original.get('suite') not in {'sample', 'full'}:
        raise RegressionError('assessment_report_invalid')
    from .layout import bind_site
    site, site_base = bind_site(site, site_file.parent, original['suite'])
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    report = deepcopy(original)
    report.pop('comparison', None)
    assessment_source = source_identity(Path(__file__).resolve().parents[2])['sha256']
    report.update(acceptance_policy=ACCEPTANCE_POLICY, acceptance_policy_sha256=ACCEPTANCE_POLICY_SHA256,
        assessment={'kind': 'post_hoc_no_model_calls', 'model_calls_added': 0,
                    'source_report_sha256': digest(report_file), 'source_sha256': assessment_source,
                    'policy_sha256': ACCEPTANCE_POLICY_SHA256})
    for row in report['benchmarks']:
        name = row['benchmark']
        if name not in REGISTRY or name not in site.benchmarks:
            raise RegressionError('assessment_benchmark_invalid')
        row['previous_classification'] = {'status': row['status'], 'category': row.get('category'),
                                          'acceptance_policy_sha256': original.get('acceptance_policy_sha256')}
        scope = getattr(site.benchmarks[name], report['suite'])
        root = report_file.parent / 'private' / name / 'runs'
        manifests = list(root.glob('*/manifest.json')) if root.is_dir() else []
        if scope is None or len(manifests) != 1:
            row['reassessment_status'] = 'not_run_original_scope_or_records_unavailable'
            continue
        run = manifests[0].parent
        if row.get('scoring_exit_code') != 0 or (name != 'mimic-cdm' and not (run / 'metrics.json').is_file()):
            row['reassessment_status'] = 'not_run_original_scoring_incomplete'
            continue
        for filename in ('manifest.json', 'decisions.jsonl', 'diagnostics.jsonl'):
            no_symlinks(run / filename)
        lock_path = local_path(scope.inputs.directory, site_base) / 'input-lock.json'
        no_symlinks(lock_path)
        if digest(lock_path) != scope.inputs.lock_sha256:
            raise RegressionError('assessment_input_lock_drift')
        if (row.get('identity', {}).get('input_lock_sha256') != scope.inputs.lock_sha256
                or row['identity'].get('scoring_lock_sha256') != scope.evaluation.lock_sha256
                or canonical(row['identity']) != row.get('fingerprint')):
            raise RegressionError('assessment_original_fingerprint_mismatch')
        scoring_path = local_path(scope.evaluation.directory, site_base) / 'scoring-lock.json'
        no_symlinks(scoring_path)
        if digest(scoring_path) != scope.evaluation.lock_sha256:
            raise RegressionError('assessment_scoring_lock_drift')
        lock = InputLock.model_validate(read_json(lock_path))
        manifest = read_json(run / 'manifest.json')
        metrics, metrics_path = scoring_report(run, name, sum(map(len, lock.expected_turns.values())))
        if (manifest.get('model') != report['model'] or metrics.get('model') != report['model']
                or metrics.get('run_id') != manifest.get('run_id') or metrics.get('scorer') != scope.scorer
                or canonical(manifest.get('model_config')) != row['identity']['model_config_sha256']):
            raise RegressionError('assessment_record_identity_mismatch')
        row['inference_fingerprint'] = row['fingerprint']
        row['identity']['acceptance_policy_sha256'] = ACCEPTANCE_POLICY_SHA256
        row['identity']['assessment_source_sha256'] = assessment_source
        row['fingerprint'] = canonical(row['identity'])
        row.update(assess_run(run, lock))
        row['checks']['original_status_not_cancelled'] = row['previous_classification']['status'] != 'cancelled'
        row['clinical_scores'] = numeric_summary(metrics['scored']['aggregate'])
        classify_scored_run(row, metrics['scored']['aggregate'])
        row['reassessment_status'] = 'completed_without_inference'
        row['assessment_identity'] = {'source_sha256': assessment_source, 'policy_sha256': ACCEPTANCE_POLICY_SHA256,
            'records': {filename: digest(run / filename) for filename in
                        ('manifest.json', 'decisions.jsonl', 'diagnostics.jsonl', str(metrics_path))}}
    passed = (original['status'] != 'cancelled' and bool(report['benchmarks'])
              and all(r['status'] == 'passed' for r in report['benchmarks']))
    report.update(status='passed' if passed else 'cancelled' if original['status'] == 'cancelled' else 'incomplete',
                  acceptance='passed' if passed else 'not_passed',
                  deployment_eligible=passed and all(r.get('deployment_eligible') is True for r in report['benchmarks']))
    write_reports(output, report)
    return report
