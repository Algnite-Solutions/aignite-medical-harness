#!/usr/bin/env python3
"""Offline audit of tool errors, truncation and diagnosis extraction in saved runs."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def proportion(n, d):
    return {'numerator': n, 'denominator': d, 'rate': n / d if d else None}


def events(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def payload(text):
    try:
        return json.JSONDecoder().raw_decode((text or '').lstrip())[0]
    except (ValueError, TypeError):
        return None


def capped_fields(value, prefix=''):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            path = f'{prefix}.{key}' if prefix else key
            if key == 'truncated':
                if item is True:
                    found.append(path)
                elif isinstance(item, dict):
                    found.extend(f'{path}.{k}' for k, v in item.items() if v is True)
            elif isinstance(item, (dict, list)):
                found.extend(capped_fields(item, path))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(capped_fields(item, f'{prefix}[{index}]'))
    return found


def error_category(tool, issue):
    issue = str(issue)
    if 'exactly one image evidence ID' in issue:
        return 'multi_image_argument'
    if "unexpected keyword argument 'timepoints'" in issue:
        return 'unsupported_timepoints_argument'
    if 'nonempty text analysis' in issue:
        return 'empty_visual_analysis'
    return 'fulltext_retrieval_failure' if tool == 'paper_fulltext' else 'other'


def counters():
    return {'tools': defaultdict(Counter), 'provider': defaultdict(Counter),
            'cases': 0, 'retrieval': Counter(),
            'max_main_responses': 0, 'max_main_completion_tokens': 0,
            'max_expert_completion_tokens': 0, 'max_main_prompt_tokens': 0}


def audit(root, group, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    definition = read(root / 'experiment.json')
    scoring = Path((root / 'rescoring/latest.txt').read_text().strip())
    config = read(scoring / 'manifest.json')
    assert digest(scoring / 'frozen_scoring.py') == config['frozen_files_sha256']['frozen_scoring.py']
    spec = importlib.util.spec_from_file_location('frozen_health_scoring', scoring / 'frozen_scoring.py')
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    inputs, per_run, errors, truncations, provider_errors, retrieval_errors = {}, [], [], [], [], []
    scopes = {'final_attempts': counters(), 'all_attempts': counters()}
    original_failures, corrected_failures = Counter(), Counter()
    checks = {'tool_call_result_counts_match': True, 'main_provider_trace_response_counts_match': True,
              'result_hashes_valid': True, 'attempt_log_hashes_valid': True}

    def track(path, expected=None):
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f'Input checksum mismatch: {path}')
        inputs[str(path.relative_to(root))] = actual

    track(root / 'experiment.json')
    track(scoring / 'frozen_scoring.py')
    results = sorted((root / 'groups' / group).glob('*/repeat-*/result.json'))
    for path in results:
        track(path, path.with_name('result.sha256').read_text().strip())
        result = read(path)
        if result.get('failure'):
            original_failures[result['failure']] += 1
        revised = frozen.score({'answer': result.get('answer'), 'status': result['status'],
            'reference': {'correct_answer_text': result['reference']}, 'error': result.get('error')})
        if revised['failure']:
            corrected_failures[revised['failure']] += 1
        run = {'case_id': result['case_id'], 'repeat': result['repeat'],
               'source_result': str(path.relative_to(root)), 'original_failure': result.get('failure'),
               'corrected_failure': revised['failure'], 'corrected_f1': revised['f1'],
               'prediction': revised['prediction'], 'status': result['status'], 'error': result.get('error'),
               'attempts': []}
        for attempt_index, item in enumerate(result['attempts']):
            attempt = path.parent / item['directory']
            is_final = attempt_index == len(result['attempts']) - 1
            targets = ['all_attempts'] + (['final_attempts'] if is_final else [])
            files = read(attempt / 'checksums.json')
            traces = list((attempt / 'records').glob('*/trace.jsonl'))
            if len(traces) != 1:
                raise ValueError(f'Expected one trace in {attempt}')
            for source in [traces[0], attempt / 'provider_events.jsonl', attempt / 'retrieval_events.jsonl']:
                if source.exists():
                    track(source, files[str(source.relative_to(attempt))])
            trace = events(traces[0])
            provider = events(attempt / 'provider_events.jsonl')
            retrieval = events(attempt / 'retrieval_events.jsonl')
            calls = [e for e in trace if e['kind'] == 'tool_call']
            returned = [e for e in trace if e['kind'] == 'tool_result']
            responses = [e for e in trace if e['kind'] == 'model_response']
            provider_main = [e for e in provider if e['kind'] == 'provider_response' and e.get('model_alias') == 'qwen35']
            if Counter(e['tool_call_id'] for e in calls) != Counter(e['tool_call_id'] for e in returned):
                checks['tool_call_result_counts_match'] = False
            if len(responses) != len(provider_main):
                checks['main_provider_trace_response_counts_match'] = False
            identity = {'case_id': result['case_id'], 'repeat': result['repeat'],
                        'attempt_directory': item['directory'], 'final_attempt': is_final,
                        'trace': str(traces[0].relative_to(root))}
            attempt_errors, attempt_caps, length_events = [], [], []
            for event in returned:
                data = payload(event.get('content'))
                meta = event.get('metadata') or {}
                issue = data.get('error') if isinstance(data, dict) else None
                is_error = bool(event.get('status') == 'error' or meta.get('status') == 'error' or issue)
                tool = event.get('name') or 'unknown'
                cap = capped_fields(data)
                cached = meta.get('cached') or (isinstance(data, dict) and data.get('cached'))
                for scope in targets:
                    count = scopes[scope]['tools'][tool]
                    count['calls'] += 1
                    count['errors'] += is_error
                    count['cached'] += bool(cached)
                    count['payload_caps'] += bool(cap)
                    count['unparseable_json_payloads'] += data is None
                detail = {**identity, 'tool': tool, 'tool_call_id': event['tool_call_id'],
                          'time': event.get('time'), 'step': event.get('step')}
                if is_error:
                    detail.update(error=issue or meta.get('error') or event.get('content'),
                                  finish_reason=meta.get('finish_reason'))
                    detail['category'] = error_category(tool, detail['error'])
                    detail['payload_detail'] = data.get('detail') if isinstance(data, dict) else None
                    call = next(e for e in calls if e['tool_call_id'] == event['tool_call_id'])
                    args = payload(call.get('arguments'))
                    requested = set(args.get('image_ids') or []) if isinstance(args, dict) else set()
                    later_images = set()
                    for later in returned:
                        if later.get('name') != tool or later['sequence'] <= event['sequence']:
                            continue
                        value = payload(later.get('content'))
                        if later.get('status') == 'error' or (later.get('metadata') or {}).get('status') == 'error':
                            continue
                        if isinstance(value, dict) and not value.get('error'):
                            later_images.update(value.get('image_ids') or [])
                    detail['requested_image_ids'] = sorted(requested)
                    detail['all_requested_images_later_analyzed_successfully'] = bool(requested) and requested.issubset(later_images)
                    errors.append(detail)
                    attempt_errors.append(detail)
                if cap:
                    detail = {**detail, 'capped_fields': cap,
                              'original_analysis_chars': len(meta.get('content') or ''),
                              'returned_analysis_chars': len(data.get('analysis') or '') if isinstance(data, dict) else None}
                    truncations.append(detail)
                    attempt_caps.append(detail)
            for event in provider:
                alias = event.get('model_alias', 'unknown')
                if event['kind'] not in ['provider_request', 'provider_response', 'provider_error']:
                    continue
                for scope in targets:
                    pc = scopes[scope]['provider'][alias]
                    pc[event['kind']] += 1
                    if event['kind'] == 'provider_response':
                        reason = str(event.get('finish_reason'))
                        pc['finish_reason:' + reason] += 1
                        if reason in ['length', 'max_tokens']:
                            pc['token_limit_truncations'] += 1
                if event['kind'] == 'provider_response':
                    usage = event.get('usage') or {}
                    completion = usage.get('completion_tokens') or 0
                    if event.get('finish_reason') in ['length', 'max_tokens']:
                        entry = {**identity, 'model_alias': alias, 'time': event['time'],
                                 'finish_reason': event['finish_reason'], 'usage': usage}
                        length_events.append(entry)
                        truncations.append(entry)
                    for scope in targets:
                        name = 'max_expert_completion_tokens' if alias == 'qwen35-b' else 'max_main_completion_tokens'
                        scopes[scope][name] = max(scopes[scope][name], completion)
                        if alias == 'qwen35':
                            scopes[scope]['max_main_prompt_tokens'] = max(scopes[scope]['max_main_prompt_tokens'], usage.get('prompt_tokens') or 0)
                elif event['kind'] == 'provider_error':
                    provider_errors.append({**identity, **{k:v for k,v in event.items() if k in ['time','model_alias','attempt','error','http_status']}})
            for event in retrieval:
                if event.get('kind') not in ['retrieval_request','ncbi_request']:
                    continue
                for scope in targets:
                    count = scopes[scope]['retrieval']
                    count['requests'] += 1
                    count['errors'] += event.get('status') == 'error'
                    count['retry_requests'] += (event.get('attempt') or 1) > 1
                    count['retry_successes'] += (event.get('attempt') or 1) > 1 and event.get('status') in ['received','completed']
                if event.get('status') == 'error':
                    retrieval_errors.append({**identity, **event})
            cap_hit = any('CallLimitExceeded' in str(e.get('error')) for e in trace)
            for scope in targets:
                sc = scopes[scope]
                sc['cases'] += 1
                sc['max_main_responses'] = max(sc['max_main_responses'], len(responses))
                sc['samples_with_tool_errors'] = sc.get('samples_with_tool_errors', 0) + bool(attempt_errors)
                sc['samples_with_payload_caps'] = sc.get('samples_with_payload_caps', 0) + bool(attempt_caps)
                sc['samples_with_token_truncations'] = sc.get('samples_with_token_truncations', 0) + bool(length_events)
                sc['samples_hitting_main_call_limit'] = sc.get('samples_hitting_main_call_limit', 0) + cap_hit
            run['attempts'].append({'directory': item['directory'], 'final_attempt': is_final,
                'main_responses': len(responses), 'tool_calls': dict(Counter(e['name'] for e in calls)),
                'tool_errors': len(attempt_errors), 'payload_caps': len(attempt_caps),
                'token_limit_truncations': len(length_events), 'main_call_limit_hit': cap_hit})
        per_run.append(run)
    for scope, counts in scopes.items():
        counts['tools'] = dict(counts['tools'])
        for name in definition['groups'][group]:
            counts['tools'].setdefault(name, Counter())
        for name, count in counts['tools'].items():
            count['error_rate'] = proportion(count['errors'], count['calls'])
            count['payload_cap_rate'] = proportion(count['payload_caps'], count['calls'])
        total = sum(count['calls'] for count in counts['tools'].values())
        counts['tool_error_rate'] = proportion(sum(count['errors'] for count in counts['tools'].values()), total)
        counts['sample_tool_error_rate'] = proportion(counts.get('samples_with_tool_errors', 0), counts['cases'])
        counts['sample_payload_cap_rate'] = proportion(counts.get('samples_with_payload_caps', 0), counts['cases'])
        counts['sample_token_limit_truncation_rate'] = proportion(counts.get('samples_with_token_truncations', 0), counts['cases'])
        for alias, count in counts['provider'].items():
            count['token_limit_truncation_rate'] = proportion(count['token_limit_truncations'], count['provider_response'])
    count = len(results)
    normal = sum(r['status'] == 'completed' for r in per_run)
    recovered = sum(r['original_failure'] == 'missing_final_diagnosis' and r['corrected_failure'] is None for r in per_run)
    final_errors = [e for e in errors if e['final_attempt']]
    categories = Counter(e['category'] for e in final_errors)
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'experiment': str(root), 'group': group,
        'completed_results': count, 'expected_results': definition['case_count'] * definition['repeats'],
        'group_complete': count == definition['case_count'] * definition['repeats'],
        'model_calls_for_audit': 0, 'source_files_modified': False, 'integrity_checks': checks,
        'definitions': {'primary_scope': 'One selected final attempt per saved result (400 samples). all_attempts separately includes failed transport attempts.',
            'tool_error': 'tool_result status=error, metadata status=error, or a nonempty top-level error in its decoded JSON payload. Empty search results are not errors.',
            'token_truncation': 'Provider finish_reason length or max_tokens, split by main Agent and visual expert; provider records counted once, not again from trace.',
            'payload_cap': 'Explicit true truncated flag in returned tool JSON. This is configured text clipping, separate from model generation truncation.',
            'extraction_failure': 'Fixed v3 parser finds no explicit final diagnosis in an otherwise completed textual answer. Empty-content failed runs are reported separately.'},
        'scopes': scopes, 'extraction': {'parser_version': config['parser_version'], 'original_failures': dict(original_failures),
            'corrected_failures': dict(corrected_failures), 'recovered_explicit_diagnoses': recovered,
            'missing_final_diagnosis_all_samples': proportion(corrected_failures['missing_final_diagnosis'], count),
            'missing_final_diagnosis_completed_text_runs': proportion(corrected_failures['missing_final_diagnosis'], normal),
            'no_scoreable_final_answer_all_causes': proportion(sum(corrected_failures.values()), count)},
        'tool_error_categories': {category: {'calls': n,
            'affected_samples': len({(e['case_id'], e['repeat']) for e in final_errors if e['category'] == category})}
            for category, n in categories.items()},
        'invalid_argument_calls_all_requested_images_later_recovered': sum(
            e['category'] in ['multi_image_argument', 'unsupported_timepoints_argument']
            and e['all_requested_images_later_analyzed_successfully'] for e in final_errors),
        'corrected_avg_at_8_f1': sum(r['corrected_f1'] for r in per_run) / count if count == definition['case_count'] * definition['repeats'] else None}
    # Verify every original input remained unchanged throughout the audit.
    for relative, expected in inputs.items():
        if digest(root / relative) != expected:
            raise ValueError(f'Source file changed during audit: {relative}')
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [('summary.json', summary), ('per_run.json', per_run), ('tool_errors.json', errors),
        ('truncations.json', truncations), ('provider_errors.json', provider_errors),
        ('retrieval_errors.json', retrieval_errors), ('source_checksums.json', inputs)]:
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    shutil.copy2(__file__, out / 'audit_source.py')
    (out / 'checksums.json').write_text(json.dumps({p.name: digest(p) for p in out.iterdir() if p.is_file()}, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--group', default='without_pubmed')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = args.out or args.experiment / 'audits' / (args.group + '_health_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    summary = audit(args.experiment, args.group, out)
    print(json.dumps({'output': str(out), **summary}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
