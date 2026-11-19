"""Concurrent real Search UI runs; one shared server pool, original inputs unchanged."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_search_case_studies as S

STOP = False


def load(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def eligibility(records):
    """A positive illustrative case need not win under every selection metric."""
    rows = {r['condition']['name']: r for r in records}
    baseline = rows.get('00_plain_d0')
    if not baseline:
        return False, False
    normal_wrong = (baseline['judge']['status'] == 'judged' and baseline['judge']['score'] == 0
                    and baseline['report']['status'] == 'completed')
    selected = (len(rows) == 7 and normal_wrong
                and any(rows[n]['judge'].get('score') == 1 for n in
                        ('01_semantic_d1', '02_semantic_d2', '03_evidence_d1', '04_evidence_d2'))
                and any(rows[n]['judge'].get('score') == 1 for n in ('05_oracle_d1', '06_oracle_d2')))
    preferred = selected and any(rows[a]['judge'].get('score') == 0 and rows[b]['judge'].get('score') == 1
                    for a, b in [('01_semantic_d1', '02_semantic_d2'), ('03_evidence_d1', '04_evidence_d2')])
    return bool(selected), bool(preferred)


def baseline_rejected(records):
    baseline = next((r for r in records if r['condition']['name'] == '00_plain_d0'), None)
    return bool(baseline and not (baseline['judge']['status'] == 'judged'
                and baseline['judge']['score'] == 0 and baseline['report']['status'] == 'completed'))


def prioritize_ready(ready, records, case_ids):
    return sorted(ready, key=lambda item: (-len(records[item[0]]), case_ids.index(item[0]), item[1]))


def export_case(root, plan, cid, records):
    chosen, preferred = eligibility(records)
    exports = []
    if chosen:
        target = Path(plan['desktop']) / f"case_{int(cid.rsplit('-', 1)[-1]):03d}"
        target.mkdir(parents=True, exist_ok=True)
        for row in sorted(records, key=lambda r: r['condition']['name']):
            path = target / (row['condition']['name'] + '.html')
            exports.append(S.export_snapshot(row['report']['run_dir'], path, row['judge'],
                '按结局筛选的展示性case study，不是总体实验成绩；所有七组原样展示，Oracle使用标准诊断选路。',
                api_base=row.get('api_base', 'http://127.0.0.1:7860')))
        S.save(target / 'results.json', {'case_id': cid, 'selected': True, 'depth2_improvement': preferred,
            'all_seven_results': [{'condition': r['condition'], 'prediction': r['report'].get('prediction'),
                'f1': r['report'].get('f1'), 'judge': r['judge'], 'run_id': r['report']['id']} for r in records],
            'exports': exports, 'selection_rule': plan['selection']})
        (target / 'README.txt').write_text('展示性病例，按结果筛选，不代表总体成绩。七组均显示真实结果，并非每组都正确。\n'
            'HTML完整嵌入输入、分支、选择、评分、工具结果与原始推理。所有未入选原始记录保留在：' + str(root) + '\n')
    return {'case_id': cid, 'selected': chosen, 'depth2_improvement': preferred, 'records': records, 'exports': exports}


def execute(root):
    plan = load(root / 'plan.json')
    base = plan['api_base']
    limit = plan.get('trajectory_concurrency', 8)
    conditions = {c['name']: c for c in plan['conditions']}
    case_ids = [f'medthink-test-{n:06d}' for n in plan['candidate_case_numbers']]
    prior = load(root / 'case_results.json', [])
    # Completed, rejected baselines need no new model calls. A positive d1 case
    # prematurely skipped by the older d2-only controller is explicitly reopened.
    finished = {v['case_id']: v for v in prior if v['selected'] or baseline_rejected(v['records'])
                or len(v['records']) == 7}
    cases = {}
    records = {}
    launched = {}
    active = {}
    judging = {}
    exports_pending = {}
    executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix='case-study-finalize')

    for cid in case_ids:
        folder = root / 'cases' / cid
        folder.mkdir(parents=True, exist_ok=True)
        cases[cid] = S.api('/api/medthink/cases/' + cid, base=base)
        records[cid] = {name: load(folder / (name + '.json')) for name in conditions
                        if (folder / (name + '.json')).exists()}
        for name in conditions:
            launch = load(folder / (name + '_launch.json'))
            if launch and name not in records[cid] and cid not in finished:
                launched[cid, name] = launch
                active[cid, name] = launch

    def finish_report(cid, name, report, origin):
        verdict = S.judge(root, report, cases[cid])
        row = {'condition': conditions[name], 'report': report, 'judge': verdict, 'api_base': origin}
        S.save(root / 'cases' / cid / (name + '.json'), row)
        return row

    def launch(cid, name):
        folder = root / 'cases' / cid
        payload = {**plan['ui_defaults'], **conditions[name], 'case_id': cid, 'model': 'qwen35-pool',
                   'max_inflight': plan.get('request_concurrency', 32)}
        payload.pop('name', None)
        S.save(folder / (name + '_request.json'), payload)
        known = {v['id'] for v in S.api('/api/search/runs', base=base)['runs']}
        try:
            report = S.api('/api/search/runs', payload, base=base)
        except urllib.error.HTTPError as exc:
            if exc.code == 409:
                return False
            raise
        except (OSError, ValueError):
            listing = S.api('/api/search/runs', base=base)
            matches = [v for v in listing['runs'] if v['id'] not in known and v['case_id'] == cid
                       and v['metric'] == payload['metric'] and v['depth'] == payload['depth']]
            if len(matches) != 1:
                raise RuntimeError('Ambiguous POST outcome; preserve request and do not duplicate')
            report = S.api('/api/search/runs/' + matches[0]['id'] + '?limit=1', base=base)['report']
        report['_case_study_api_base'] = base
        S.save(folder / (name + '_launch.json'), report)
        launched[cid, name] = report
        active[cid, name] = report
        print(json.dumps({'event': 'launched', 'case': cid, 'condition': name, 'run_id': report['id'],
                          'api_base': base, 'time': S.now()}), flush=True)
        return True

    try:
        while True:
            for key, value in list(active.items()):
                cid, name = key
                origin = value.get('_case_study_api_base', 'http://127.0.0.1:7860')
                value = S.api('/api/search/runs/' + value['id'] + '?limit=1', base=origin)['report']
                value['_case_study_api_base'] = origin
                active[key] = value
                if value['status'] not in S.ACTIVE:
                    active.pop(key)
                    value.pop('_case_study_api_base')
                    judging[key] = executor.submit(finish_report, cid, name, value, origin)
            for key, future in list(judging.items()):
                if future.done():
                    row = future.result()
                    records[key[0]][key[1]] = row
                    judging.pop(key)
                    print(json.dumps({'event': 'judged', 'case': key[0], 'condition': key[1],
                                      'prediction': row['report'].get('prediction'), 'judge': row['judge']}, ensure_ascii=False), flush=True)

            for cid in case_ids:
                rr = list(records[cid].values())
                if cid in finished or cid in exports_pending or any(k[0] == cid for k in active) or any(k[0] == cid for k in judging):
                    continue
                if baseline_rejected(rr) or len(rr) == 7:
                    exports_pending[cid] = executor.submit(export_case, root, plan, cid, rr)
            for cid, future in list(exports_pending.items()):
                if future.done():
                    finished[cid] = future.result()
                    exports_pending.pop(cid)
                    merged = [finished[c] for c in case_ids if c in finished]
                    S.save(root / 'case_results.json', merged)

            selected = [cid for cid, row in finished.items() if row['selected']]
            launched_new = False
            if not STOP and len(selected) < plan['target_selected_cases']:
                # First fill gaps with independent baselines, then interleave
                # independent conditions across eligible cases. Selection itself
                # still occurs only within each unchanged 8x8 Search run.
                ready = []
                for cid in case_ids:
                    if cid in finished or cid in exports_pending:
                        continue
                    if not records[cid].get('00_plain_d0'):
                        ready.append((cid, '00_plain_d0'))
                for name in conditions:
                    if name == '00_plain_d0':
                        continue
                    for cid in case_ids:
                        if cid in finished or cid in exports_pending or not records[cid].get('00_plain_d0'):
                            continue
                        if not baseline_rejected(list(records[cid].values())):
                            ready.append((cid, name))
                # Complete nearly finished seven-condition comparisons before
                # opening more conditions on new cases. This only schedules
                # independent runs; no candidate score or outcome is changed.
                ready = prioritize_ready(ready, records, case_ids)
                # Baseline breadth is bounded to three in flight to leave room
                # for the seven-condition comparisons already in progress.
                for cid, name in ready:
                    if len(active) >= limit:
                        break
                    if (cid, name) in launched or name in records[cid]:
                        continue
                    if name == '00_plain_d0' and sum(n == name for _, n in active) >= 3:
                        continue
                    launched_new = launch(cid, name) or launched_new

            S.save(root / 'progress.json', {'status': 'draining' if STOP else 'running', 'updated_at': S.now(),
                'trajectory_concurrency': limit, 'active_count': len(active), 'judging_count': len(judging),
                'active_runs': [{'case_id': c, 'condition': n, 'run_id': r['id'], 'api_base': r['_case_study_api_base'],
                    'model_requests': r.get('model_requests'), 'status': r['status']} for (c, n), r in active.items()],
                'selected_cases': selected, 'processed_cases': len(finished),
                'recorded_conditions': sum(len(v) for v in records.values())})
            if STOP:
                # UI workers keep running with all logs intact; restart attaches
                # their exact launch IDs instead of resampling.
                break
            if not active and not judging and not exports_pending and not launched_new:
                if len(selected) >= plan['target_selected_cases'] or len(finished) == len(case_ids):
                    break
            time.sleep(3)
    finally:
        executor.shutdown(wait=True)
    selected = [cid for cid, row in finished.items() if row['selected']]
    S.save(root / 'progress.json', {'status': 'stopped' if STOP else 'completed', 'updated_at': S.now(),
        'processed_cases': len(finished), 'selected_cases': selected,
        'target_selected_cases': plan['target_selected_cases'], 'active_runs_preserved': len(active)})
    (Path(plan['desktop']) / 'README.txt').write_text('MedThinkVQA展示性case study。每例7个真实运行HTML；所有组的结果原样显示。\n'
        '按结果筛选，不是总体性能评估。完整尝试记录：' + str(root) + '\n当前入选：' + str(selected) + '\n')
    if not STOP:
        from validate_search_case_studies import validate
        node = Path('/Users/rongcanpei/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')
        validation = validate(root, str(node) if node.exists() else None)
        S.save(root / 'completion.json', {'finished_at': S.now(), 'archive_validation': validation})


def main(root):
    root = Path(root).resolve()
    lock = (root / 'controller.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: globals().__setitem__('STOP', True))
    S.save(root / 'controller.json', {'pid': os.getpid(), 'started_at': S.now(), 'script': __file__, 'mode': 'parallel_shared_web_pool'})
    try:
        execute(root)
    except Exception as exc:
        S.save(root / 'controller_error.json', {'time': S.now(), 'type': type(exc).__name__, 'error': str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    main(parser.parse_args().root)
