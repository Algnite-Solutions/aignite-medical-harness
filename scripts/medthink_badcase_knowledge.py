"""Independent name-only knowledge probes for existing MedThink Agent failures.

Original case trajectories, scores, and earlier knowledge probes remain untouched.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / 'runs/experiments/medthink50_avg8_20261023_152853'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    root = REPO / 'runs/analyses' / ('medthink_badcase_knowledge_wikipedia_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    root.mkdir(parents=True, exist_ok=False)
    judge = Path((REPO / 'runs/evaluations/medthink_qwen35_judge_latest.txt').read_text().strip())
    old = Path((BASE / 'knowledge_probes/latest.txt').read_text().strip())
    sources = {str(p): sha(p) for p in [judge / 'results.json', judge / 'summary.json',
                                      BASE / 'inputs/cases.json', old / 'manifest.json', old / 'results.json']}
    judged = json.loads((judge / 'results.json').read_text())
    cases = {r['id']: r for r in json.loads((BASE / 'inputs/cases.json').read_text())}
    old_results = {r['case_id']: r for r in json.loads((old / 'results.json').read_text())}
    old_manifest = json.loads((old / 'manifest.json').read_text())
    groups = ['full_tools', 'without_pubmed']
    selected = []
    summary = {}
    for cid, case in cases.items():
        detail = {}
        for group in groups:
            rows = [r for r in judged if r['case_id'] == cid and r['group'] == group]
            assert len(rows) == 8
            for row in rows:
                sources[row['source_path']] = row['source_sha256']
            ncorrect = sum(r['score'] for r in rows)
            failures = Counter((r.get('judge') or {}).get('status', 'original_failure') for r in rows)
            detail[group] = {'correct': ncorrect, 'repeats': 8,
                             'zero_accepted': ncorrect == 0,
                             'all_eight_judged_incorrect': ncorrect == 0 and failures['judged'] == 8,
                             'status_counts': dict(failures),
                             'original_mean_token_f1': sum(r['original_f1'] for r in rows) / 8,
                             'outputs': [{k: r.get(k) for k in ['repeat', 'prediction', 'reference', 'original_failure',
                                                               'judge', 'source_path', 'source_sha256']} for r in rows]}
        if any(d['zero_accepted'] for d in detail.values()):
            row = {'case_id': cid, 'disease': case['reference']['correct_answer_text'], 'baseline': detail}
            selected.append(row)
            folder = root / 'probes' / cid
            folder.mkdir(parents=True)
            if cid in old_results:
                for p in (old / cid).iterdir():
                    if p.is_file():
                        shutil.copy2(p, folder / p.name)
                        sources[str(p)] = sha(p)
                save(folder / 'reuse_provenance.json', {'source': str(old / cid), 'result_sha256': sha(old / cid / 'result.json'),
                                                       'reused_original_response': True, 'new_model_call': False})
    for group in groups:
        rows = [r for r in judged if r['group'] == group]
        summary[group] = {'cases': 50, 'repeats_per_case': 8,
                          'zero_accepted_cases': sum(r['baseline'][group]['zero_accepted'] for r in selected),
                          'all_eight_judged_incorrect_cases': sum(r['baseline'][group]['all_eight_judged_incorrect'] for r in selected),
                          'correct_outputs': sum(r['score'] for r in rows)}
    manifest = {'created_at': now(), 'repo': str(REPO), 'output': str(root),
                'source_judge': str(judge), 'source_original_probes': str(old),
                'selection': 'Union of two plain Agent groups with zero accepted diagnoses across eight attempts. Incomplete judgments and original output failures are separately flagged.',
                'judging_limitation': 'Existing reference-guided Qwen self-judge, not clinician-adjudicated ground truth.',
                'case_count': len(selected), 'reused_probes': sum(r['case_id'] in old_results for r in selected),
                'new_probes': sum(r['case_id'] not in old_results for r in selected),
                'system_prompt': old_manifest['system_prompt'], 'question_template': old_manifest['question_template'],
                'model_config': old_manifest['model_config'],
                'endpoints': [f'http://127.0.0.1:{p}/v1/chat/completions' for p in range(8000, 8004)],
                'workers': 8, 'timeout_seconds': 600, 'transport_retries': 2,
                'name_only': True, 'tools': None, 'images': None, 'case_history': None,
                'retrieved_sources_not_supplied_to_model': True,
                'no_pretraining_membership_inference': True,
                'group_summary': summary, 'baseline_outputs_modified': False}
    assert len(selected) == 47 and manifest['new_probes'] == 28 and manifest['reused_probes'] == 19
    assert all(sha(p) == h for p, h in sources.items())
    save(root / 'manifest.json', manifest)
    save(root / 'cases.json', selected)
    save(root / 'source_checksums.json', sources)
    shutil.copy2(__file__, root / 'runner.py')
    (REPO / 'runs/analyses/medthink_badcase_knowledge_latest.txt').write_text(str(root) + '\n')
    return root, manifest


def execute(root):
    root = Path(root)
    manifest = json.loads((root / 'manifest.json').read_text())
    cases = json.loads((root / 'cases.json').read_text())
    sys.path.insert(0, str(REPO / 'src'))
    from ama.web_gpu import handoff
    release = handoff(REPO, 'release', host='h20')
    save(root / 'gpu_release.json', release)
    if release.get('status') not in {'occupancy_stopped', 'no_occupancy'}:
        raise RuntimeError('Cannot verify safe GPU release: ' + str(release))
    save(root / 'process.json', {'pid': os.getpid(), 'started_at': now()})
    config = manifest['model_config']
    slots = [threading.BoundedSemaphore(2) for _ in manifest['endpoints']]

    def one(index, case):
        folder = root / 'probes' / case['case_id']
        if (folder / 'result.json').exists():
            return json.loads((folder / 'result.json').read_text())
        endpoint = manifest['endpoints'][index % len(slots)]
        payload = {k: v for k, v in config.items() if k not in {'base_url', 'api_key_env', 'tool_call_parser'}}
        payload['messages'] = [{'role': 'system', 'content': manifest['system_prompt']},
                               {'role': 'user', 'content': manifest['question_template'].format(disease=case['disease'])}]
        assert 'tools' not in payload and len(payload['messages']) == 2
        save(folder / 'request.json', {'endpoint': endpoint, 'payload': payload})
        started = time.monotonic()
        attempts = []
        for attempt in range(1, 4):
            try:
                with slots[index % len(slots)]:
                    request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(), method='POST',
                        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ.get(config['api_key_env'], 'local')})
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(request, timeout=600) as response:
                        raw = response.read()
                (folder / f'response-{attempt:02d}.json').write_bytes(raw)
                data = json.loads(raw)
                choice = data['choices'][0]
                result = {'case_id': case['case_id'], 'disease': case['disease'], 'status': 'completed',
                          'endpoint': endpoint, 'finished_at': now(), 'duration_seconds': time.monotonic() - started,
                          'finish_reason': choice.get('finish_reason'), 'usage': data.get('usage'),
                          'message': choice['message'], 'attempts': attempts + [{'attempt': attempt, 'status': 'completed'}]}
                break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError) as exc:
                http = getattr(exc, 'code', None)
                error = {'attempt': attempt, 'status': 'failed', 'error': type(exc).__name__, 'http_status': http}
                attempts.append(error)
                save(folder / f'error-{attempt:02d}.json', error)
                retry = http in {408, 429, 500, 502, 503, 504} if http else isinstance(exc, (urllib.error.URLError, TimeoutError, OSError))
                if not retry or attempt == 3:
                    result = {'case_id': case['case_id'], 'disease': case['disease'], 'status': 'failed', 'attempts': attempts}
                    break
                time.sleep(2 ** attempt)
        save(folder / 'result.json', result)
        save(folder / 'checksums.json', {p.name: sha(p) for p in folder.iterdir() if p.is_file() and p.name != 'checksums.json'})
        return result

    try:
        results = []
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = [executor.submit(one, i, case) for i, case in enumerate(cases)]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                save(root / 'progress.json', {'completed': len(results), 'expected': len(cases), 'updated_at': now()})
                print(json.dumps({'case_id': result['case_id'], 'status': result['status'], 'completed': len(results)}, ensure_ascii=False), flush=True)
        save(root / 'results.json', sorted(results, key=lambda r: r['case_id']))
        save(root / 'completed.json', {'time': now(), 'count': len(results),
                                     'original_sources_unchanged': all(sha(p) == h for p, h in json.loads((root / 'source_checksums.json').read_text()).items())})
    finally:
        # Restore checks all actual UI/batch work and remote GPU activity before starting occupancy.
        save(root / 'gpu_restoration.json', handoff(REPO, 'restore', host='h20'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--execute')
    args = parser.parse_args()
    if args.prepare:
        root, manifest = prepare()
        print(json.dumps({'output': str(root), 'cases': manifest['case_count'], 'reused': manifest['reused_probes'], 'new': manifest['new_probes']}))
    elif args.execute:
        execute(args.execute)
    else:
        parser.error('Choose --prepare or --execute ROOT')
