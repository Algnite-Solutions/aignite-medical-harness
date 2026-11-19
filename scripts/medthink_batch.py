#!/usr/bin/env python3
"""Isolated, resumable MedThink tool-ablation experiment using the UI Agent path."""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time
import unicodedata

from ama import retrieval_state
from ama.model import Model, ModelError
from ama.recorder import write_json
from ama.web import WebApp
from ama.web_medthink import MedThinkDataset, MEDTHINK_SYSTEM, short_answer_comparison

GROUPS = {
    'full_tools': ['pubmed_search', 'paper_fulltext', 'clinical_trial_search', 'analyze_images'],
    'without_pubmed': ['paper_fulltext', 'clinical_trial_search', 'analyze_images'],
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checksum_tree(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*')) if p.is_file()
            and p.name not in {'checksums.json', 'checksums.json.tmp'}}


def verify_tree(root, checksums):
    for name, digest in checksums.items():
        if sha(root / name) != digest:
            raise ValueError(f'Integrity check failed: {root / name}')


def tokens(text):
    return re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', text or '').lower())


def token_f1(prediction, reference):
    p, r = Counter(tokens(prediction)), Counter(tokens(reference))
    overlap = sum((p & r).values())
    pn, rn = sum(p.values()), sum(r.values())
    return {'precision': overlap / pn if pn else 0.0, 'recall': overlap / rn if rn else 0.0,
            'f1': 2 * overlap / (pn + rn) if pn + rn else 0.0,
            'prediction_tokens': list(p.elements()), 'reference_tokens': list(r.elements())}


def score(report):
    reference = report['reference']['correct_answer_text']
    prediction = short_answer_comparison(report.get('answer'), report['reference'])['predicted_diagnosis']
    failure = (None if prediction else 'missing_final_diagnosis') if report['status'] == 'completed' else report['status']
    result = token_f1(prediction if failure is None else '', reference)
    return {**result, 'prediction': prediction, 'reference': reference, 'failure': failure,
            'answer': report.get('answer'), 'status': report['status'], 'error': report.get('error')}


def transient_error(error, http_status=None):
    return http_status in {408, 429, 500, 502, 503, 504} or any(s in (error or '') for s in
        ['model connection failed:', 'model endpoint returned HTTP 408', 'model endpoint returned HTTP 429',
         'model endpoint returned HTTP 500', 'model endpoint returned HTTP 502', 'model endpoint returned HTTP 503',
         'model endpoint returned HTTP 504', 'worker interrupted before recording a result'])


class RecordedModel(Model):
    """Record expert requests/responses too; only failed expert transports are retried."""
    def __init__(self, name, config, timeout, log):
        super().__init__(name, config, timeout)
        self.log = log

    def event(self, **fields):
        with self.log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': now(), 'model_alias': self.name, **fields}, ensure_ascii=False) + '\n')

    def complete(self, history, tools=None, *, tool_choice=None):
        retrieval_state.event_path.set(self.log.with_name('retrieval_events.jsonl'))
        observer = self.on_request
        def capture(request):
            self.event(kind='provider_request', **request)
            if observer:
                observer(request)
        self.on_request = capture
        try:
            for attempt in range(3 if self.name == 'qwen35-b' else 1):
                try:
                    reply = super().complete(history, tools, tool_choice=tool_choice)
                    self.event(kind='provider_response', attempt=attempt + 1, message=reply,
                               usage=self.last_usage, finish_reason=self.last_finish_reason)
                    return reply
                except ModelError as exc:
                    self.event(kind='provider_error', attempt=attempt + 1, error=str(exc), http_status=exc.http_status)
                    if self.name != 'qwen35-b' or attempt == 2 or not transient_error(str(exc), exc.http_status):
                        raise
                    time.sleep(2 ** attempt)
        finally:
            self.on_request = observer


class FrozenDataset:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = read(self.root / 'experiment.json')
        self.path = Path(self.manifest['source_path'])
        self.cases = {row['id']: row for row in read(self.root / 'inputs/cases.json')}

    def case(self, case_id):
        return copy.deepcopy(self.cases[case_id]['case'])

    def reference(self, case_id):
        return copy.deepcopy(self.cases[case_id]['reference'])

    def image(self, case_id, index):
        item = self.cases[case_id]['images'][str(index)]
        path = self.root / item['path']
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError(f'Frozen input changed: {path}')
        return raw, path.suffix, f'medthink-image-{index:02d}{path.suffix}'

    def fingerprint(self):
        return self.manifest['source_sha256']


def prepare(root, project, count=50, repeats=8):
    root, project = Path(root).resolve(), Path(project).resolve()
    if root.exists():
        raise ValueError('Use a new experiment directory; an existing experiment is never overwritten.')
    root.mkdir(parents=True)
    (root / 'inputs').mkdir()
    config = read(project / 'ama.json')
    config = {'models': {key: config['models'][key] for key in ('qwen35', 'qwen35-b')}}
    write_json(root / 'ama.json', config)
    source = MedThinkDataset(project / 'datasets/MedThinkVQA/test.parquet')
    index = source.list_cases()['cases'][:count]
    if len(index) != count or repeats < 1:
        raise ValueError('Invalid sample size')
    # Only group zero is needed for the first 50 rows; cache rows to avoid re-decoding the same group.
    rows = []
    remaining = count
    for group in range(source.reader.metadata.num_row_groups):
        table = source.reader.read_row_group(group)
        rows.extend(table.slice(0, min(remaining, table.num_rows)).to_pylist())
        remaining -= min(remaining, table.num_rows)
        if not remaining:
            break
    frozen = []
    for item, row in zip(index, rows):
        case_id = item['id']
        source.cache[case_id] = row
        case, reference = source.case(case_id), source.reference(case_id)
        if not tokens(reference['correct_answer_text']):
            raise ValueError(f'Empty reference diagnosis: {case_id}')
        images = {}
        folder = root / 'inputs' / case_id
        folder.mkdir()
        for image in case['images']:
            idx = image['index']
            raw, suffix, _ = source.image(case_id, idx)
            path = folder / (f'image-{idx:02d}' + suffix)
            path.write_bytes(raw)
            images[str(idx)] = {'path': str(path.relative_to(root)), 'sha256': sha(path)}
        frozen.append({'id': case_id, 'case': case, 'reference': reference, 'images': images})
    write_json(root / 'inputs/cases.json', frozen)
    snapshot = root / 'snapshot'
    shutil.copytree(project / 'src/ama', snapshot / 'src/ama', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    shutil.copy2(project / 'scripts/medthink_batch.py', snapshot / 'scripts/medthink_batch.py')
    shutil.copy2(project / 'pyproject.toml', snapshot / 'pyproject.toml')
    write_json(root / 'environment.json', {'python': sys.version,
        'packages': sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions())})
    manifest = {'schema_version': 1, 'created_at': now(), 'dataset': 'MedThinkVQA', 'split': 'test',
        'source_path': str(source.path), 'source_sha256': source.fingerprint(),
        'case_ids': [r['id'] for r in frozen], 'case_count': count, 'repeats': repeats,
        'groups': GROUPS, 'group_order': list(GROUPS), 'expected_runs': count * repeats * len(GROUPS),
        'agent_config': {'model': 'qwen35', 'system': MEDTHINK_SYSTEM, 'thinking': True,
                         'temperature': 1.0, 'max_calls': 32},
        'input_config': {'agent_image_indices': [], 'include_findings': False, 'instruction': ''},
        'metric': {'name': 'diagnosis_token_f1_avg_at_8',
                   'normalization': 'NFKC, lowercase, [a-z0-9]+ tokenization, multiset overlap; no synonym mapping',
                   'extraction': 'Last nonempty standalone Final diagnosis: line, using the existing UI parser',
                   'aggregation': 'Mean of 8 per-run F1 scores per case, then mean across 50 cases',
                   'failure_score': 0.0, 'fixed_denominator_per_group': count * repeats},
        'retry_policy': {'max_sample_attempts': 3, 'retry_completed_answers': False,
                         'sample_retry': 'Transient model connection/HTTP failures or interrupted worker only',
                         'retrieval_attempts': 2, 'expert_transport_attempts': 3},
        'source_snapshot_sha256': checksum_tree(snapshot), 'input_sha256': checksum_tree(root / 'inputs'),
        'model_config_sha256': sha(root / 'ama.json')}
    write_json(root / 'experiment.json', manifest)
    (root / 'groups').mkdir()
    write_json(root / 'progress.json', {'status': 'prepared', 'completed': 0, 'expected': manifest['expected_runs']})
    return manifest


def attempt_outcome(attempt, report=None):
    if report is None:
        reports = list((attempt / 'records/medthink').glob('*/report.json'))
        report = read(reports[0]) if len(reports) == 1 else None
    if not report or report['status'] == 'running':
        return {'status': 'interrupted', 'error': 'worker interrupted before recording a result',
                'retryable': True, 'run_id': report.get('id') if report else None}
    trace = [json.loads(line) for line in (Path(report['run_dir']) / 'trace.jsonl').read_text().splitlines()]
    model_events = [e for e in trace if e['kind'] == 'model_response']
    tools = [e for e in trace if e['kind'] == 'tool_call']
    return {'status': report['status'], 'run_id': report['id'], 'error': report.get('error'),
            'retryable': report['status'] != 'completed' and transient_error(report.get('error')),
            'score': score(report), 'main_model_responses': len(model_events),
            'main_reasoning_responses': sum(bool(e.get('reasoning_content')) for e in model_events),
            'tool_calls': dict(Counter(e['name'] for e in tools)),
            'tool_errors': sum(e.get('status') == 'error' or e.get('metadata', {}).get('status') == 'error' or
                               '"error":' in str(e.get('content', '')) for e in trace if e['kind'] == 'tool_result')}


def run_job(root, group, case_id, repeat, model_factory=None):
    root = Path(root)
    manifest = read(root / 'experiment.json')
    job = root / 'groups' / group / case_id / f'repeat-{repeat:02d}'
    job.mkdir(parents=True, exist_ok=True)
    result_path = job / 'result.json'
    if result_path.exists():
        if sha(result_path) != (job / 'result.sha256').read_text().strip():
            raise ValueError(f'Changed result: {result_path}')
        result = read(result_path)
        for item in result['attempts']:
            verify_tree(job / item['directory'], read(job / item['directory'] / 'checksums.json'))
        return result
    attempts = []
    final = None
    for attempt_num in range(1, 4):
        attempt = job / f'attempt-{attempt_num:02d}'
        if attempt.exists():
            if (attempt / 'outcome.json').exists():
                outcome = read(attempt / 'outcome.json')
                if (attempt / 'checksums.json').exists():
                    verify_tree(attempt, read(attempt / 'checksums.json'))
            else:
                outcome = attempt_outcome(attempt)
                write_json(attempt / 'outcome.json', outcome)
            if not (attempt / 'checksums.json').exists():
                write_json(attempt / 'checksums.json', checksum_tree(attempt))
        else:
            attempt.mkdir()
            log = attempt / 'provider_events.jsonl'
            factory = model_factory or (lambda name, config, timeout: RecordedModel(name, config, timeout, log))
            app = WebApp(root / 'ama.json', attempt / 'records', model_factory=factory)
            app.medthink.dataset = FrozenDataset(root)
            config = {**manifest['agent_config'], 'tools': manifest['groups'][group]}
            payload = {'case_id': case_id, **manifest['input_config'], 'config': config}
            write_json(attempt / 'input.json', payload)
            started = app.medthink.start(payload)
            session = app.sessions[started['id']]
            session.completed.wait()
            # Completion of the model thread precedes the persisted evaluation report.
            report_deadline = time.monotonic() + 30
            while True:
                report = app.medthink.get(started['id'])
                if report['status'] != 'running':
                    break
                if time.monotonic() > report_deadline:
                    raise RuntimeError('Evaluation report was not finalized after the model thread completed')
                time.sleep(0.1)
            outcome = attempt_outcome(attempt, report)
            write_json(attempt / 'outcome.json', outcome)
            write_json(attempt / 'checksums.json', checksum_tree(attempt))
        attempts.append({'directory': attempt.name, **outcome})
        final = outcome
        if not outcome['retryable']:
            break
        if attempt_num < 3:
            time.sleep(2 ** attempt_num)
    reference = FrozenDataset(root).reference(case_id)['correct_answer_text']
    result = {'group': group, 'case_id': case_id, 'repeat': repeat, 'finished_at': now(), 'attempts': attempts,
              **(final.get('score') or {**token_f1('', reference), 'prediction': None, 'reference': reference,
                                        'failure': final['status'], 'status': final['status'], 'error': final.get('error')})}
    result_bytes = (json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    (job / 'result.sha256').write_text(hashlib.sha256(result_bytes).hexdigest() + '\n')
    write_json(result_path, result)
    return result


def aggregate(manifest, results):
    groups = {}
    n, k = manifest['case_count'], manifest['repeats']
    for group in manifest['groups']:
        rows = [r for r in results if r['group'] == group]
        case_scores = []
        for case in manifest['case_ids']:
            case_rows = [r for r in rows if r['case_id'] == case]
            case_scores.append({'case_id': case, 'completed': len(case_rows),
                'avg_at_8_f1': sum(r['f1'] for r in case_rows) / k if len(case_rows) == k else None,
                'scores': {str(r['repeat']): r['f1'] for r in case_rows}})
        groups[group] = {'completed': len(rows), 'expected': n * k,
            'avg_at_8_f1': sum(r['f1'] for r in rows) / (n * k) if len(rows) == n * k else None,
            'completed_samples_mean_f1': sum(r['f1'] for r in rows) / len(rows) if rows else None,
            'failures': dict(Counter(r['failure'] for r in rows if r.get('failure'))), 'cases': case_scores}
    ready = all(g['avg_at_8_f1'] is not None for g in groups.values())
    return {'updated_at': now(), 'status': 'completed' if ready else 'running', 'completed': len(results),
            'expected': manifest['expected_runs'], 'metric': manifest['metric'], 'groups': groups,
            'full_minus_without_pubmed': groups['full_tools']['avg_at_8_f1'] - groups['without_pubmed']['avg_at_8_f1'] if ready else None}


def run(root, workers=4):
    root = Path(root).resolve()
    lock = (root / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(root / 'experiment.json')
    verify_tree(root / 'snapshot', manifest['source_snapshot_sha256'])
    verify_tree(root / 'inputs', manifest['input_sha256'])
    if sha(root / 'ama.json') != manifest['model_config_sha256']:
        raise ValueError('Frozen model config changed')
    # Caffeinate is launched by the caller; no state is shared with the interactive UI.
    results = []
    for path in sorted((root / 'groups').glob('*/*/repeat-*/result.json')):
        if sha(path) != path.with_name('result.sha256').read_text().strip():
            raise ValueError(f'Changed result: {path}')
        result = read(path)
        for attempt in result['attempts']:
            verify_tree(path.parent / attempt['directory'], read(path.parent / attempt['directory'] / 'checksums.json'))
        results.append(result)
    completed = {(r['group'], r['case_id'], r['repeat']) for r in results}
    write_json(root / 'process.json', {'pid': os.getpid(), 'started_at': now(), 'workers': workers})
    print(json.dumps({'event': 'started', 'time': now(), 'root': str(root), 'workers': workers,
                      'completed': len(results), 'expected': manifest['expected_runs']}), flush=True)
    try:
        for group in manifest['group_order']:
            jobs = [(group, case, repeat) for repeat in range(1, manifest['repeats'] + 1)
                    for case in manifest['case_ids'] if (group, case, repeat) not in completed]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(run_job, root, *job): job for job in jobs}
                for future in as_completed(futures):
                    try:
                        result = future.result()
                    except BaseException:
                        for pending in futures:
                            pending.cancel()
                        raise
                    results.append(result)
                    summary = aggregate(manifest, results)
                    write_json(root / 'summary.json', summary)
                    write_json(root / 'progress.json', {k: summary[k] for k in ('status', 'completed', 'expected', 'updated_at')})
                    print(json.dumps({'event': 'sample_completed', 'time': now(), 'group': result['group'],
                          'case_id': result['case_id'], 'repeat': result['repeat'], 'f1': result['f1'],
                          'failure': result.get('failure'), 'completed': len(results), 'expected': manifest['expected_runs']}), flush=True)
        write_json(root / 'summary.json', aggregate(manifest, results))
        write_json(root / 'results.json', results)
        write_json(root / 'progress.json', {'status': 'completed', 'completed': len(results),
                                           'expected': manifest['expected_runs'], 'finished_at': now()})
    except BaseException as exc:
        write_json(root / 'progress.json', {'status': 'stopped', 'completed': len(results),
                                           'expected': manifest['expected_runs'], 'error': f'{type(exc).__name__}: {exc}', 'time': now()})
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--project', type=Path, default=Path.cwd())
    prep.add_argument('--count', type=int, default=50)
    prep.add_argument('--repeats', type=int, default=8)
    execute = sub.add_parser('run')
    execute.add_argument('--out', type=Path, required=True)
    execute.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.action == 'prepare':
        result = prepare(args.out, args.project, args.count, args.repeats)
        print(json.dumps({'directory': str(args.out.resolve()), 'expected_runs': result['expected_runs']}))
    else:
        run(args.out, args.workers)


if __name__ == '__main__':
    main()
