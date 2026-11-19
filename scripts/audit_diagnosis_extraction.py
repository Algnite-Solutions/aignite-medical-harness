#!/usr/bin/env python3
"""Audit and rescore existing answers without model calls or editing experiment results."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import inspect
import hashlib
import json
from pathlib import Path
import re
import shutil

from ama.web_medthink import short_answer_comparison
from scripts.medthink_batch import aggregate, read, score, sha


def audit(root, out, source_audit=None):
    root, out = Path(root).resolve(), Path(out).resolve()
    # Take a fixed list while the independent experiment continues running.
    paths = ([root / row['source_result'] for row in read(Path(source_audit) / 'cases.json')]
             if source_audit else sorted(root.glob('groups/*/*/repeat-*/result.json')))
    originals = []
    for path in paths:
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != path.with_name('result.sha256').read_text().strip():
            raise ValueError(f'Result integrity failure: {path}')
        originals.append((path, digest, json.loads(raw)))
    out.mkdir(parents=True, exist_ok=False)
    manifest = read(root / 'experiment.json')
    created_at = datetime.now(timezone.utc).isoformat()
    rows, corrected, original_results = [], [], []
    for path, digest, original in originals:
        original_results.append(original)
        revised = score({'answer': original.get('answer'), 'status': original['status'],
                         'reference': {'correct_answer_text': original['reference']},
                         'error': original.get('error')})
        corrected.append({**original, **revised})
        changed = original.get('prediction') != revised['prediction']
        # Expand presentation support only; an explicit diagnosis label is still required.
        if original.get('prediction') is not None and changed:
            raise ValueError(f'Parser unexpectedly changed an existing prediction: {path}')
        answer = original.get('answer') or ''
        labels = [line for line in answer.splitlines()
                  if re.search(r'(?:Final diagnosis|最终诊断)\s*[：:]', line, re.I)]
        detail = {'group': original['group'], 'case_id': original['case_id'], 'repeat': original['repeat'],
                  'source_result': str(path.relative_to(root)), 'source_sha256': digest,
                  'original_prediction': original.get('prediction'), 'prediction_v2': revised['prediction'],
                  'original_failure': original.get('failure'), 'failure_v2': revised['failure'],
                  'original_f1': original['f1'], 'f1_v2': revised['f1'],
                  'reference': original['reference'], 'extraction_changed': changed,
                  'explicit_diagnosis_lines': labels}
        if original.get('failure'):
            attempt = path.parent / original['attempts'][-1]['directory']
            trace = next((attempt / 'records').glob('*/trace.jsonl'))
            events = [json.loads(line) for line in trace.read_text().splitlines()]
            responses = [e for e in events if e['kind'] == 'model_response']
            requests = [e for e in events if e['kind'] == 'model_request']
            last = responses[-1] if responses else {}
            request = requests[-1]['payload'] if requests else {}
            detail['final_response_evidence'] = {
                'trace': str(trace.relative_to(root)), 'finish_reason': last.get('finish_reason'),
                'step': last.get('step'), 'usage': last.get('usage'),
                'content_empty': not bool((last.get('content') or '').strip()),
                'reasoning_chars': len(last.get('reasoning_content') or ''),
                'max_tokens': request.get('max_tokens'), 'temperature': request.get('temperature'),
                'max_calls': manifest['agent_config']['max_calls'], 'error': original.get('error'),
            }
            same_line_value = any(re.search(r'(?:Final diagnosis|最终诊断)\s*[：:]\s*[^*\s]', line, re.I)
                                  for line in labels)
            detail['cause'] = (('markdown_heading_not_matched' if same_line_value else
                                'diagnosis_on_next_line_not_matched') if changed else
                               'no_final_content' if not answer else
                               'no_explicit_final_diagnosis_field' if not labels else
                               'empty_or_unsupported_final_diagnosis_field')
        rows.append(detail)
    summary = {'created_at': created_at, 'experiment': str(root), 'audited_results': len(rows),
        'parser_version': 'final_diagnosis_markdown_v3',
        'source_audit': str(source_audit) if source_audit else None,
        'rule': 'Normalize Markdown ATX headings and allow an explicit Final diagnosis label to put its value on the next nonempty text line. No semantic inference, no diagnosis shortening, no reasoning extraction.',
        'model_calls': 0, 'original_results_modified': False,
        'causes': dict(Counter(r['cause'] for r in rows if r.get('original_failure'))),
        'groups': {g: {'audited': sum(r['group'] == g for r in rows),
            'original_failures': dict(Counter(r['original_failure'] for r in rows if r['group'] == g and r['original_failure'])),
            'recovered_explicit_diagnoses': sum(r['group'] == g and r['extraction_changed'] for r in rows),
            'remaining_failures': dict(Counter(r['failure_v2'] for r in rows if r['group'] == g and r['failure_v2']))}
            for g in manifest['groups']},
        'original_scores': aggregate(manifest, original_results),
        'corrected_scores': aggregate(manifest, corrected)}
    for name, data in [('audit.json', summary), ('cases.json', rows), ('rescored_results.json', corrected)]:
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    (out / 'parser.py').write_text('import re\n\n' + inspect.getsource(short_answer_comparison))
    shutil.copy2(__file__, out / 'audit_source.py')
    for path, digest, _ in originals:
        if sha(path) != digest:
            raise ValueError(f'Original result changed during audit: {path}')
    (out / 'checksums.json').write_text(json.dumps({p.name: sha(p) for p in out.iterdir() if p.is_file()}, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--source-audit', type=Path, help='Recheck exactly the cases in an earlier audit snapshot')
    args = parser.parse_args()
    out = args.out or args.experiment / 'audits' / ('parser_v3_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    summary = audit(args.experiment, out, args.source_audit)
    print(json.dumps({'output': str(out), **{k: summary[k] for k in ['created_at', 'audited_results', 'causes', 'groups']}}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
