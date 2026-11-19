#!/usr/bin/env python3
"""Recover explicit self-report fields offline, preserving all original VQA outputs."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

FIELDS = ('probability_correct', 'evidence_sufficiency')


def explicit_scores(choice):
    """Accept unambiguous explicit fields, never infer scores from narrative prose."""
    if choice.get('finish_reason') in ('length', 'max_tokens'):
        raise ValueError('Truncated measurement remains missing')
    text = choice.get('message', {}).get('content')
    if not isinstance(text, str) or not text.strip(): raise ValueError('No final content')
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value: raise ValueError('Duplicate JSON keys are ambiguous')
            value[key] = item
        return value
    obj = json.loads(text, object_pairs_hook=unique)
    if not isinstance(obj, dict): raise ValueError('Expected a JSON object')
    def pair(value, path):
        numbers = {}
        for key, upper in zip(FIELDS, (1, 10)):
            item = value[key]
            if isinstance(item, str):
                try: item = float(item.strip())
                except ValueError: raise ValueError('Non-numeric explicit score')
            if type(item) not in (int, float) or not math.isfinite(item) or not 0 <= item <= upper:
                raise ValueError('Explicit score out of range or invalid')
            numbers[key] = item
        return numbers, path
    # Top-level fields are the requested assessment; extra explanation is not data loss.
    if all(key in obj for key in FIELDS):
        value, path = pair(obj, '$')
        return {**value, 'source_json_path': path, 'ignored_extra_fields': sorted(set(obj)-set(FIELDS))}
    candidates = []
    def visit(value, path, depth=0):
        if not isinstance(value, dict) or depth > 5: return
        if all(key in value for key in FIELDS):
            candidates.append(pair(value, path)); return
        for key, child in value.items():
            # Do not mistake scores of alternative diagnoses for the requested self-assessment.
            if any(word in key.casefold() for word in ('alternative', 'differential', 'competing')): continue
            if isinstance(child, dict): visit(child, path+'.'+key, depth+1)
    visit(obj, '$')
    if not candidates: raise ValueError('Explicit required numeric fields absent')
    values = {tuple(value[key] for key in FIELDS) for value, _ in candidates}
    if len(values) != 1: raise ValueError('Conflicting nested assessments')
    value, path = candidates[0]
    return {**value, 'source_json_path': path, 'equivalent_paths': [p for _, p in candidates]}


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); temporary.replace(path)


def derive(source, target):
    sys.path.insert(0, str(source/'snapshot/scripts'))
    import medthink_vlm_confidence as V
    results = []; recovered = []; unresolved = []; checksums = {}
    for path in sorted(source.glob('cases/*/result.json')):
        original = read(path); checksums[str(path)] = sha(path)
        result = copy.deepcopy(original)
        trace_path = path.parent/'trace.jsonl'
        responses = {}
        for line in trace_path.open():
            try: event = json.loads(line)
            except ValueError: continue  # A concurrently appended incomplete last line is not a response.
            if event.get('kind') == 'model_response' and event.get('role') == 'confidence_elicitation':
                responses[event['label']] = event['response_path']
        for answer in result['rows']:
            assessment = answer.get('self_assessment', {})
            if not answer.get('answer') or assessment.get('status') == 'completed': continue
            p = responses.get(f"confidence/{answer['sample']}/self")
            record = {'case_id': result['case_id'], 'sample': answer['sample']}
            if not p:
                unresolved.append({**record, 'reason': 'no saved measurement response'}); continue
            checksums[p] = sha(p)
            try: value = explicit_scores(read(p)['choices'][0])
            except (ValueError, TypeError, KeyError) as exc:
                unresolved.append({**record, 'reason': str(exc)}); continue
            answer['original_self_assessment'] = assessment
            answer['self_assessment'] = {'status': 'completed_offline_explicit_field_recovery', 'value': value,
                                         'source_response': p, 'source_sha256': checksums[p]}
            answer['scores']['verbal_probability'] = value['probability_correct']
            answer['scores']['evidence_sufficiency_proxy'] = value['evidence_sufficiency']/10
            recovered.append({**record, **value, 'source_response': p})
        folder = target/'cases'/result['case_id']; folder.mkdir(parents=True, exist_ok=True)
        save(folder/'result.json', result)
        for name in ('trace.jsonl', 'input_manifest.json', 'initial_input.json.gz', 'reference_judgments.json', 'provider'):
            link = folder/name
            if not link.exists() and (path.parent/name).exists(): link.symlink_to((path.parent/name).resolve())
        results.append(result)
    complete = (source/'exit.json').exists() and len(results) == 50
    summary = V.publish(target, results, 'completed' if complete else 'running_offline_rescoring')
    from vlm_confidence_median import apply_median
    summary = apply_median(target, summary, results, V)
    audit = {'time': now(), 'source_root': str(source), 'original_results_untouched': True,
             'no_model_calls': True, 'completed_cases': len(results), 'recovered_measurements': len(recovered),
             'unresolved_measurements': len(unresolved), 'recovered': recovered, 'unresolved': unresolved,
             'scope': 'Only explicit self-report field extraction changes; VQA generations, judgments, P(True) and other confidence metrics remain unchanged.',
             'source_checksums': checksums}
    assert all(sha(p) == digest for p, digest in checksums.items())
    save(target/'recovery_audit.json', audit)
    save(target/'source_checksums.json', checksums)
    from vlm_confidence_tables import write_tables
    write_tables(target, summary, results, V.NAMES)
    return summary, audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True); ap.add_argument('--target', type=Path, required=True)
    ap.add_argument('--watch', action='store_true'); a = ap.parse_args()
    source, target = a.source.resolve(), a.target.resolve()
    target.mkdir(parents=True, exist_ok=True); (target/'inputs').mkdir(exist_ok=True)
    shutil.copy2(source/'inputs/cases.json', target/'inputs/cases.json')
    if not (target/'protocol.json').exists():
        protocol = read(source/'protocol.json')
        protocol['offline_self_report_parser'] = 'Explicit exact-name numeric fields, top-level or unambiguous nested JSON objects; permit extra keys/numeric strings; reject conflicting/duplicate/missing fields and truncated outputs. Never infer from prose.'
        save(target/'protocol.json', protocol)
        save(target/'manifest.json', {'created_at': now(), 'source_root': str(source), 'source_manifest_sha256': sha(source/'manifest.json'),
                                     'analysis_script_sha256': sha(__file__), 'no_model_calls': True})
    (source/'rescoring/latest.txt').write_text(str(target)+'\n')
    previous = None
    while True:
        result_files = sorted(source.glob('cases/*/result.json'))
        key = (len(result_files), (source/'exit.json').exists())
        if key != previous:
            summary, audit = derive(source, target)
            print(json.dumps({'time': now(), 'completed_cases': summary['completed_cases'], 'recovered': audit['recovered_measurements'], 'unresolved': audit['unresolved_measurements']}), flush=True)
            previous = key
        if not a.watch or key[1]: break
        # This is a local file-only scoring worker; it sends no prompts or notifications.
        time.sleep(30)


if __name__ == '__main__': main()
