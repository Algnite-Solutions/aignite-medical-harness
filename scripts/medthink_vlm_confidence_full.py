#!/usr/bin/env python3
"""Extend the frozen direct-VLM confidence experiment to the entire test split."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE/'snapshot/scripts' if (HERE/'snapshot/scripts').is_dir() else HERE
sys.path.insert(0, str(SCRIPTS))
import medthink_vlm_confidence as V
from rescore_vlm_confidence import explicit_scores
from vlm_confidence_median import apply_median
from vlm_confidence_tables import write_tables

B, C, STOP = V.B, V.C, V.STOP


class InfrastructureFailure(RuntimeError):
    pass


def robust_self_assess(index, answer, context, provider):
    response = provider.complete(context+[{'role': 'user', 'content': B.SELF_PROMPT+json.dumps(answer)}],
        label=f'confidence/{index}/self', role='confidence_elicitation',
        extra={'response_format': {'type': 'json_object'}})
    return explicit_scores(response['choice'])


def guarded_safe(fn):
    try:
        if STOP.is_set(): raise InterruptedError('User stopped the experiment')
        return {'status': 'completed', 'value': fn()}
    except (urllib.error.URLError, TimeoutError, OSError, B.ModelError, InfrastructureFailure) as exc:
        raise InfrastructureFailure(f'{type(exc).__name__}: {exc}') from exc
    except Exception as exc:
        if STOP.is_set(): raise InterruptedError('User stopped the experiment') from exc
        return {'status': 'measurement_failed', 'error': f'{type(exc).__name__}: {exc}'}


def deduplicate_response_copies(folder):
    """Preserve both raw response paths/bytes using one inode per identical copy."""
    saved = 0
    for canonical in (folder/'provider').glob('*/response.json'):
        for attempt in canonical.parent.glob('attempt-*/response.json'):
            if attempt.stat().st_ino == canonical.stat().st_ino: continue
            if B.sha(attempt) != B.sha(canonical): continue
            replacement = attempt.with_suffix('.hardlink.tmp')
            os.link(canonical, replacement)
            size = attempt.stat().st_size
            replacement.replace(attempt)
            saved += size
    return saved


def publish(root, results, status):
    total = B.read(root/'plan.json')['expected_cases']
    results = sorted(results, key=lambda r: r['case_id'])
    rows = [r for result in results for r in result['rows']]
    labeled = [r for r in rows if r.get('correct') in (0, 1)]
    common = [r for r in labeled if all(r['scores'].get(m) is not None for m in B.METHODS)]
    metrics = [C.evaluate(rows, m, calibration=m in B.PROBABILITIES) for m in B.METHODS]
    if status == 'completed':
        for metric in metrics:
            metric['auroc_case_bootstrap_95'] = C.clustered_auc_interval(rows, metric['method'])
    summary = {'time': B.now(), 'status': status, 'completed_cases': len(results), 'expected_cases': total,
        'completed_answers': len(rows), 'expected_answers': total*8, 'labeled_answers': len(labeled),
        'correct_answers': sum(r['correct'] for r in labeled),
        'accuracy_on_labeled': sum(r['correct'] for r in labeled)/len(labeled) if labeled else None,
        'missing_labels': len(rows)-len(labeled), 'methods': metrics,
        'quadrants': {m: V.Q.quadrants(results, m) for m in B.METHODS},
        'absolute_probability_quadrants': {}, 'common_answer_count': len(common),
        'matched_methods': [C.evaluate(common, m, calibration=m in B.PROBABILITIES) for m in B.METHODS],
        'agent_loop': False, 'tools': [], 'reused_cases': 50, 'new_cases_completed': max(0, len(results)-50),
        'input': 'All original images plus question and clinical history.',
        'correctness': 'Reference-guided Qwen semantic diagnosis judge, blinded to confidence and rationale; not independent clinical adjudication.',
        'missing_policy': 'Use actual valid denominators; missing is not medically incorrect.',
        'interim_warning': 'Thresholds and estimates remain provisional until the full test split is processed.'}
    B.save(root/'results.json', results)
    V.render_report(root, summary, results)
    summary = apply_median(root, summary, results, V)
    summary['interim_warning'] = 'Thresholds remain provisional until all '+str(total)+' cases finish.'
    B.save(root/'summary.json', summary)
    write_tables(root, summary, results, V.NAMES)
    page = root/'report.html'
    text = page.read_text().replace('50病例 ×', str(total)+'病例 ×').replace('/50病例', '/'+str(total)+'病例').replace('/400回答', '/'+str(total*8)+'回答')
    page.write_text(text)
    progress = {k: summary[k] for k in ['time', 'status', 'completed_cases', 'expected_cases',
        'completed_answers', 'expected_answers', 'labeled_answers', 'reused_cases', 'new_cases_completed']}
    B.save(root/'progress.json', progress)
    return summary


def prepare(root, source, repo):
    if root.exists(): raise ValueError('Use a fresh experiment directory')
    source, repo = source.resolve(), repo.resolve()
    original = B.read(source/'manifest.json')
    for path, digest in original['frozen_files'].items():
        if B.sha(source/path) != digest: raise ValueError('Original snapshot changed: '+path)
    root.mkdir(parents=True)
    shutil.copytree(source/'snapshot', root/'snapshot')
    for name in ['rescore_vlm_confidence.py', 'vlm_confidence_median.py', 'vlm_confidence_midrange.py', 'vlm_confidence_tables.py']:
        shutil.copy2(repo/'scripts'/name, root/'snapshot/scripts'/name)
    shutil.copy2(__file__, root/'runner.py')
    shutil.copy2(__file__, root/'snapshot/scripts/medthink_vlm_confidence_full.py')
    from ama.web_medthink import MedThinkDataset
    import pyarrow.parquet as pq
    dataset_path = repo/'datasets/MedThinkVQA/test.parquet'
    dataset = MedThinkDataset(dataset_path)
    dataset._load()
    reader = pq.ParquetFile(dataset_path)
    total = reader.metadata.num_rows
    if total != 720: raise ValueError('Unexpected test split size')
    old_rows = B.read(source/'inputs/cases.json')
    if len(old_rows) != 50: raise ValueError('Expected the existing first 50 cases')
    old_corrected = source/'rescoring/explicit_confidence_parser_v2_20261027_1332'
    old_checks = {}
    rows, image_count = [], 0
    index = 0
    for batch in reader.iter_batches(batch_size=4):
        for raw in batch.to_pylist():
            index += 1
            case_id = f'medthink-test-{index:06d}'
            dataset.cache = OrderedDict([(case_id, raw)])
            case, reference = dataset.case(case_id), dataset.reference(case_id)
            if index <= 50:
                row = old_rows[index-1]
                if row['id'] != case_id or row['case'] != case or row['reference'] != reference:
                    raise ValueError('Existing case does not match parquet: '+case_id)
                for key, item in row['images'].items():
                    pixels, _, _ = dataset.image(case_id, int(key))
                    if hashlib.sha256(pixels).hexdigest() != item['sha256']:
                        raise ValueError('Existing pixels differ: '+case_id+'/'+key)
                    dest = root/item['path']; dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.symlink_to((source/item['path']).resolve())
                folder = root/'cases'/case_id; folder.mkdir(parents=True)
                corrected = old_corrected/'cases'/case_id/'result.json'
                old_checks[str(corrected)] = B.sha(corrected)
                old_checks[str(source/'cases'/case_id/'result.json')] = B.sha(source/'cases'/case_id/'result.json')
                shutil.copy2(corrected, folder/'result.json')
                for child in (source/'cases'/case_id).iterdir():
                    if child.name == 'result.json': continue
                    name = 'original_checksums.json' if child.name == 'checksums.json' else child.name
                    (folder/name).symlink_to(child.resolve())
                B.save(folder/'reused_source.json', {'corrected_result': str(corrected), 'corrected_sha256': B.sha(corrected),
                    'original_result': str(source/'cases'/case_id/'result.json'), 'original_sha256': B.sha(source/'cases'/case_id/'result.json'),
                    'no_new_model_calls': True})
                checks = B.read(folder/'original_checksums.json')
                checks.update({'result.json': B.sha(folder/'result.json'), 'reused_source.json': B.sha(folder/'reused_source.json')})
                B.save(folder/'checksums.json', checks)
            else:
                images = {}
                for image in case['images']:
                    slot = image['index']; pixels, suffix, _ = dataset.image(case_id, slot)
                    dest = root/'inputs'/case_id/f'image-{slot:02d}{suffix}'
                    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(pixels)
                    images[str(slot)] = {'path': str(dest.relative_to(root)), 'sha256': hashlib.sha256(pixels).hexdigest()}
                row = {'id': case_id, 'case': case, 'reference': reference, 'images': images}
            rows.append(row); image_count += len(row['images'])
    B.save(root/'inputs/cases.json', rows)
    plan = copy.deepcopy(B.read(source/'plan.json'))
    plan.update(created_at=B.now(), expected_cases=total, source_experiment=str(source), reused_cases=50,
        new_case_count=total-50, case_concurrency=4, minimum_free_disk_gib=16,
        resume_policy='Reuse generated responses and completed results; never resample a generated invalid answer.')
    B.save(root/'plan.json', plan)
    protocol = copy.deepcopy(B.read(source/'protocol.json'))
    protocol.update(created_at=plan['created_at'], expected_cases=total,
        sampling_unit=f'{total} cases times 8 independent direct multi-image VQA answers; not an Agent experiment.',
        scope='Full test split; first 50 reused unchanged; remaining 670 are a separately reported extension cohort.',
        dataset={'path': str(dataset_path), 'sha256': B.sha(dataset_path), 'cases': total, 'images': image_count},
        self_report_parser='Same explicit field parser v2 as the first-50 corrected analysis; prompts and generation unchanged.',
        storage='Raw JSON response paths and bytes preserved; identical provider/attempt copies share an inode.',
        infrastructure_policy='Pause dispatch and preserve partial case if transport failure remains after the existing request retry budget; do not advance through the test set with infrastructure failures.')
    B.save(root/'protocol.json', protocol)
    B.save(root/'reuse_checksums.json', old_checks)
    reused = [B.read(p) for p in (root/'cases').glob('*/result.json')]
    publish(root, reused, 'prepared')
    frozen = {str(p.relative_to(root)): B.sha(p) for parent in [root/'inputs', root/'snapshot'] for p in parent.rglob('*') if p.is_file()}
    frozen.update({name: B.sha(root/name) for name in ['plan.json', 'protocol.json', 'runner.py']})
    B.save(root/'manifest.json', {'created_at': B.now(), 'frozen_files': frozen, 'source_experiment': str(source),
        'source_manifest_sha256': B.sha(source/'manifest.json'), 'reuse_checksums': old_checks,
        'validation': {'cases': len(rows), 'images': image_count, 'first_50_match': True, 'new_model_calls': 0}})
    (repo/'runs/experiments/medthink_full_vlm_confidence_latest.txt').write_text(str(root)+'\n')
    print(json.dumps({'prepared': str(root), 'cases': total, 'images': image_count, 'reused': len(reused)}), flush=True)


def execute(root):
    plan = B.read(root/'plan.json')
    for path, digest in B.read(root/'manifest.json')['frozen_files'].items():
        if B.sha(root/path) != digest: raise ValueError('Frozen file changed: '+path)
    lock = (root/'worker.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in [signal.SIGTERM, signal.SIGINT]: signal.signal(sig, lambda *_: STOP.set())
    B.save(root/'worker.json', {'pid': os.getpid(), 'started_at': B.now()})
    B.self_assess = robust_self_assess
    V.safe = guarded_safe
    pool = B.WebReplicas(Path(plan['runtime_repo']), plan['web_pool'])
    done = [B.read(p) for p in (root/'cases').glob('*/result.json')]
    completed = {r['case_id'] for r in done}
    pending = iter(r for r in B.read(root/'inputs/cases.json') if r['id'] not in completed)
    paused = False
    try:
        B.save(root/'gpu_preparation.json', pool.begin('direct-vlm-confidence-full-test'))
        publish(root, done, 'running')
        with ThreadPoolExecutor(max_workers=plan['case_concurrency']) as executor:
            active = {}
            def submit():
                nonlocal paused
                if STOP.is_set() or paused: return
                if shutil.disk_usage(root).free < plan['minimum_free_disk_gib']*1024**3:
                    paused = True
                    B.save(root/'worker_error.json', {'time': B.now(), 'error': 'Disk free space safety floor; dispatch paused'})
                    return
                row = next(pending, None)
                if row is not None: active[executor.submit(V.run_case, root, row, plan, pool)] = row['id']
            for _ in range(plan['case_concurrency']): submit()
            while active:
                finished, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    case_id = active.pop(future)
                    try:
                        result = future.result()
                        saved = deduplicate_response_copies(root/'cases'/case_id)
                        B.save(root/'cases'/case_id/'storage.json', {'identical_copy_bytes_saved': saved, 'response_bytes_unchanged': True})
                        done.append(result)
                        publish(root, done, 'draining' if paused or STOP.is_set() else 'running')
                        print(json.dumps({'time': B.now(), 'event': 'case_completed', 'case_id': case_id, 'completed': len(done)}), flush=True)
                    except BaseException as exc:
                        paused = True
                        B.save(root/'case_failures'/f'{case_id}.json', {'time': B.now(), 'error': f'{type(exc).__name__}: {exc}', 'partial_records_preserved': True})
                        B.save(root/'worker_error.json', {'time': B.now(), 'case_id': case_id, 'error': f'{type(exc).__name__}: {exc}', 'remaining_cases_not_attempted': True})
                    submit()
        status = 'completed' if len(done) == plan['expected_cases'] else 'paused_infrastructure_or_user'
        publish(root, done, status)
        if status != 'completed': raise RuntimeError('Batch paused; inspect worker_error.json and preserved case records')
    finally:
        pool.stop_health_monitor(); B.save(root/'pool_final.json', pool.snapshot())


def supervise(root):
    with (root/'runner.log').open('ab', buffering=0) as out:
        child = subprocess.Popen([sys.executable, str(root/'runner.py'), '--root', str(root), '--execute'],
            stdin=subprocess.DEVNULL, stdout=out, stderr=out)
        B.save(root/'launch_worker.json', {'pid': child.pid, 'time': B.now()})
        for sig in [signal.SIGTERM, signal.SIGINT]:
            signal.signal(sig, lambda s, _: child.send_signal(s) if child.poll() is None else None)
        code = child.wait()
    B.save(root/'exit.json', {'code': code, 'time': B.now()})
    B.save(root/'gpu_restoration.json', B.restore(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true'); parser.add_argument('--execute', action='store_true')
    parser.add_argument('--supervise', action='store_true'); parser.add_argument('--source', type=Path)
    args = parser.parse_args(); root = args.root.resolve()
    if args.prepare: prepare(root, args.source, HERE.parent)
    elif args.execute: execute(root)
    elif args.supervise: supervise(root)
    else: parser.error('Choose a mode')


if __name__ == '__main__': main()
