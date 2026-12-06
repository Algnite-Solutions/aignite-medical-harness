"""Bounded aggregate performance reporting and local automatic-Check comparison."""
from __future__ import annotations

import math
import copy
import json
import re
import time
from pathlib import Path

from .inputs import canonical, digest, read_json

POLICY = 'ama-check-performance-v1'
SCORES = {'diagnosis_accuracy_auto', 'accuracy', 'case_mean_score', 'mean_observation_f1', 'mean_rouge_l_f1',
          'binary_accuracy', 'open_exact_match', 'open_token_f1', 'exact_match', 'token_f1'}
COMPARISON_KEYS = ('suite', 'benchmark', 'regression_config_version', 'input_lock_sha256', 'scoring_lock_sha256', 'scorer',
    'scorer_implementation_sha256', 'model_config_sha256', 'inference_sha256', 'output_contract_version',
    'max_calls', 'request_timeout_seconds', 'concurrency', 'output_protocol_sha256', 'recovery_policy')


def number(v):
    return type(v) in {int, float} and math.isfinite(v)


def scorer_identity(source):
    """Conservatively hash scoring, schema and importer dependencies, excluding runner code."""
    root = Path(source)/'ama'
    # The coordinator may inspect a checkout with a different scorer layout.
    versioned = ('pathvqa_score.py', 'medframeqa_score.py', 'cxr_report_v2.py', 'task_metrics.py')
    files = [root/'scorer.py', root/'cli.py', root/'data.py', root/'cxr_report.py', root/'decisions.py',
             *(root/name for name in versioned if (root/name).is_file()),
             *sorted((root/'evaluation').rglob('*.py')),
             *sorted((root/'importers').glob('*.py')), *sorted((root/'_vendor').rglob('*.py'))]
    return canonical({str(p.relative_to(root)): digest(p) for p in files})


def request_metrics(calls, rows, expected):
    successful = [c for c in calls if not c.get('error')]
    usage, perf = {}, {'successful_requests': len(successful), 'requests': len(calls),
        'length_requests': sum((c.get('response_metadata') or {}).get('finish_reason') == 'length' for c in calls),
        'finish_known_requests': sum((c.get('response_metadata') or {}).get('finish_reason') is not None for c in calls),
        'expected_stages': expected,
        'parsed_stages': sum(row.get('decision') is not None for row in rows),
        'strict_stages': sum(r.get('output_validation', {}).get('strict_compliance') is True for r in rows)}
    for key, label in [('prompt_tokens', 'input'), ('completion_tokens', 'output')]:
        values = [(c.get('usage') or {}).get(key) for c in successful]
        values = [v for v in values if number(v) and v >= 0]
        usage[key] = sum(values) if values else None
        perf[label+'_usage_requests'] = len(values)
        perf['mean_'+label+'_tokens'] = sum(values)/len(values) if values else None
    perf['truncation_rate'] = perf['length_requests']/len(calls) if calls and perf['finish_known_requests'] == len(calls) else None
    perf['strict_format_rate'] = perf['strict_stages']/expected if expected else None
    return {'usage': usage, 'performance': perf}


def comparison_identity(row):
    identity = row.get('identity', {})
    keys = COMPARISON_KEYS + (('tools_release_sha256', 'tool_probe_policy_sha256') if row['benchmark'] == 'mimic-cdm' else ())
    if not isinstance(identity, dict) or any(k not in identity or (identity[k] is None and k != 'recovery_policy') for k in keys):
        return None
    return {k: identity[k] for k in keys}


def compare_row(row, old):
    current, previous = comparison_identity(row), comparison_identity(old)
    if current is None or previous is None:
        return 'missing_comparison_identity'
    differing = [key for key in current if current[key] != previous.get(key)]
    return 'different_' + differing[0] if differing else None


def history_name(ci):
    if ci.get('event') == 'manual_check' and str(ci.get('check_id', '')).isdigit():
        return 'manual-check-'+str(ci['check_id'])
    if str(ci.get('run_id', '')).isdigit() and str(ci.get('run_attempt', '')).isdigit():
        return str(ci['run_id'])+'-'+str(ci['run_attempt'])
    return None


def store_manual_baseline(report, root, verified_check, *, completed_at=None):
    """Store a newly completed Check after the trusted host fetched it from GitHub.

    The caller must pass the actual GitHub Check response; never a target-container
    claim. This is a comparison seed only and cannot issue a deployment receipt.
    """
    value = copy.deepcopy(report)
    ci = value['ci']
    check_id = str(verified_check.get('id', ''))
    repository = ci['repository']
    expected_url = 'https://api.github.com/repos/'+repository+'/check-runs/'+check_id
    if (value.get('reporting_policy') != POLICY or not check_id.isdigit()
            or verified_check.get('status') != 'completed'
            or verified_check.get('head_sha') != ci.get('head_sha')
            or not re.fullmatch('[a-f0-9]{40}', ci.get('head_sha', ''))
            or verified_check.get('url') != expected_url):
        raise ValueError('manual_check_identity_unverified')
    ci.update(event='manual_check', check_id=check_id, baseline_source='trusted_manual_check_seed',
              verified_check={'id': check_id, 'status': 'completed', 'head_sha': verified_check['head_sha'],
                              'url': verified_check['url'],
                              'html_url': 'https://github.com/'+repository+'/runs/'+check_id})
    value['deployment_eligible'] = False
    for row in value['benchmarks']:
        row['deployment_eligible'] = False
    directory = Path(root)/history_name(ci)
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    (directory/'public').mkdir(mode=0o700)
    (directory/'public'/'report.json').write_text(json.dumps(value, allow_nan=False)+'\n')
    (directory/'finished.json').write_text(json.dumps({'finished_at': time.time() if completed_at is None else completed_at,
                                                    'candidate_retained': False})+'\n')
    return directory


def attach_previous(report, root):
    try:
        _attach_previous(report, root)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        for row in report['benchmarks']:
            row['comparison'] = {'comparable': False, 'reason': 'comparison_history_unavailable'}


def _attach_previous(report, root):
    """Only completed, versioned coordinator reports from this repository are eligible.

    Legacy manual experiment/reassessment reports never carry this provenance.
    New manual Check seeds require the trusted host to verify completed GitHub identity. Status and
    score are deliberately not filters: an unsuccessful Check is still history.
    """
    ci = report.get('ci', {})
    if not all(k in ci for k in ('repository', 'head_sha')) or not Path(root).is_dir():
        for row in report['benchmarks']:
            row['comparison'] = {'comparable': False, 'reason': 'missing_ci_provenance'}
        return
    candidates = []
    for directory in Path(root).iterdir():
        if directory.is_symlink() or not directory.is_dir() or directory.name == history_name(ci):
            continue
        path = directory/'public'/'report.json'
        if not (directory/'finished.json').is_file() or path.is_symlink() or not path.is_file():
            continue
        try:
            old = read_json(path)
            source = old.get('ci', {})
            finished = read_json(directory/'finished.json').get('finished_at')
            valid_source = source.get('event') in {'pull_request', 'push', 'workflow_dispatch'}
            if source.get('event') == 'manual_check':
                valid_source = (source.get('baseline_source') == 'trusted_manual_check_seed'
                                and old.get('deployment_eligible') is False
                                and str(source.get('check_id', '')).isdigit()
                                and source.get('verified_check', {}).get('status') == 'completed'
                                and source['verified_check'].get('head_sha') == source.get('head_sha')
                                and source['verified_check'].get('id') == source.get('check_id')
                                and source['verified_check'].get('url') == 'https://api.github.com/repos/'+ci['repository']+'/check-runs/'+source['check_id'])
            if (old.get('reporting_policy') == POLICY and source.get('repository') == ci['repository']
                    and valid_source and directory.name == history_name(source)
                    and isinstance(old.get('benchmarks'), list)
                    and all(isinstance(r, dict) and r.get('benchmark') in {'mimic-cdm', 'mimic-cxr', 'pathvqa'} for r in old['benchmarks'])
                    and isinstance(source.get('head_sha'), str) and len(source['head_sha']) == 40
                    and number(finished) and 0 < finished <= time.time()):
                candidates.append((finished, old))
        except (ValueError, OSError, TypeError, KeyError, AttributeError):
            continue
    candidates.sort(reverse=True, key=lambda x: x[0])
    for row in report['benchmarks']:
        reason = 'first_check_no_previous_baseline'
        row['comparison'] = {'comparable': False, 'reason': reason}
        for _, old in candidates:
            previous = next((r for r in old['benchmarks'] if r['benchmark'] == row['benchmark']), None)
            if previous is None:
                reason = 'benchmark_not_in_previous_check'
                continue
            mismatch = compare_row(row, previous)
            if mismatch:
                reason = mismatch
                continue
            row['comparison'] = {'comparable': True, 'reason': 'comparison_identity_matches',
                'run_id': old['ci'].get('run_id'), 'run_attempt': old['ci'].get('run_attempt'),
                'check_id': old['ci'].get('check_id'),
                'head_sha': old['ci']['head_sha'], 'clinical_scores': previous.get('clinical_scores', {}), 'performance': previous.get('performance', {})}
            break
        if not row['comparison']['comparable']:
            row['comparison']['reason'] = reason


def score_value(value):
    if isinstance(value, dict):
        return value.get('value')
    return value


def summary(report):
    lines = [f"AMA regression: {report['status']} ({report['category']})", '',
        '| Task | Status / stages | Medical score (Δ previous comparable Check) | Mean input / output tokens | Truncation | Strict format / parsed |',
        '|---|---|---|---|---|---|']
    notes = []
    fmt = lambda v: f'{v:.4f}' if number(v) else 'unknown'
    for row in report['benchmarks']:
        perf, comp = row.get('performance', {}), row.get('comparison', {})
        scores = []
        for key, value in row.get('clinical_scores', {}).items():
            v = score_value(value)
            previous = score_value(comp.get('clinical_scores', {}).get(key))
            delta = f' ({v-previous:+.4f})' if number(v) and number(previous) and comp.get('comparable') else ''
            denominator = f" [{value.get('num')}/{value.get('den')}]" if isinstance(value, dict) else ''
            scores.append(key + ': ' + fmt(v) + denominator + delta)
        def metric(key):
            value, old = perf.get(key), comp.get('performance', {}).get(key)
            return fmt(value)+(f' ({value-old:+.4f})' if comp.get('comparable') and number(value) and number(old) else '')
        tokens = metric('mean_input_tokens')+' / '+metric('mean_output_tokens')
        tokens += f" (usage {perf.get('input_usage_requests', '?')}/{perf.get('successful_requests', '?')} input, {perf.get('output_usage_requests', '?')}/{perf.get('successful_requests', '?')} output successful requests)"
        trunc = metric('truncation_rate')+f" [{perf.get('length_requests', '?')}/{perf.get('requests', '?')} requests; finish known {perf.get('finish_known_requests', '?')}]"
        strict = metric('strict_format_rate')+f" [{perf.get('strict_stages', '?')}/{perf.get('expected_stages', row.get('expected_turns', '?'))} stages]"
        strict += f"; parsed {perf.get('parsed_stages', '?')}/{perf.get('expected_stages', row.get('expected_turns', '?'))}"
        status = row.get('status', 'unknown')+f" {row.get('observed_turns', '?')}/{row.get('expected_turns', '?')}"
        if row.get('status') != 'passed' and row.get('category'):
            status += ' (' + row['category'] + ')'
        lines.append('| '+row['benchmark']+' | '+status+' | '+('; '.join(scores) or 'unavailable')+' | '+tokens+' | '+trunc+' | '+strict+' |')
        if comp.get('comparable'):
            identifier = comp.get('check_id') or comp['run_id']
            suffix = '/runs/' if comp.get('check_id') else '/actions/runs/'
            url = 'https://github.com/'+report['ci']['repository']+suffix+identifier
            notes += ['', row['benchmark']+f": compared with [Check run {identifier}]({url}), head `{comp['head_sha']}`."]
        else:
            notes += ['', row['benchmark']+': '+comp.get('reason', 'first_check_no_previous_baseline')+'.']
    lines += notes
    lines += ['', 'CI success means evaluation completed reliably. Model quality is reported; deployment eligibility remains separately gated by the Decision contract.',
              'Token means exclude unsuccessful requests and unknown usage; coverage is shown. Strict format uses every expected stage, including missing outputs. Model identity is configuration based; immutable model weights are not verified.']
    return '\n'.join(lines)+'\n'
