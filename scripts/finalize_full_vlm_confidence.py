#!/usr/bin/env python3
"""File-only postprocessing for a finished full-test VLM confidence experiment."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def read(path): return json.loads(Path(path).read_text())
def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); temporary.replace(path)


def case_interval(values):
    values = np.asarray(values, dtype=float)
    if not len(values): return None
    random = np.random.default_rng(20261027)
    # Chunk bootstrap draws so large cohorts do not need an unbounded array.
    means = np.concatenate([values[random.integers(0, len(values), (500, len(values)))].mean(axis=1) for _ in range(20)])
    return np.quantile(means, [.025, .975]).tolist()


def selection(results, methods):
    report = []
    for method in methods:
        cases = []
        for result in results:
            valid = [r for r in result['rows'] if type(r.get('correct')) is int and r['correct'] in (0, 1)
                and type(r.get('scores', {}).get(method)) in (int, float) and np.isfinite(r['scores'][method])]
            if len(valid) < 2: continue
            best = max(r['scores'][method] for r in valid)
            top = [r for r in valid if r['scores'][method] == best]
            baseline = float(np.mean([r['correct'] for r in valid]))
            chosen = float(np.mean([r['correct'] for r in top]))
            cases.append({'case_id': result['case_id'], 'valid_candidates': len(valid),
                'random_accuracy': baseline, 'selected_accuracy': chosen, 'gain': chosen-baseline,
                'oracle_accuracy': max(r['correct'] for r in valid),
                'varying_scores': len({r['scores'][method] for r in valid}) > 1})
        report.append({'method': method, 'n_cases': len(cases), 'case_constant_not_eligible_for_answer_ranking': not any(c['varying_scores'] for c in cases),
            'selected_accuracy': float(np.mean([c['selected_accuracy'] for c in cases])) if cases else None,
            'random_accuracy': float(np.mean([c['random_accuracy'] for c in cases])) if cases else None,
            'oracle_accuracy': float(np.mean([c['oracle_accuracy'] for c in cases])) if cases else None,
            'gain': float(np.mean([c['gain'] for c in cases])) if cases else None,
            'gain_case_bootstrap_95': case_interval([c['gain'] for c in cases]), 'cases': cases})
    return report


def run(root, analysis):
    protocol = read(analysis/'plan.json')
    while not (root/'exit.json').exists(): time.sleep(30)
    exit_record = read(root/'exit.json')
    if exit_record['code'] != 0 or read(root/'progress.json')['status'] != 'completed':
        save(analysis/'status.json', {'status': 'generation_incomplete', 'exit': exit_record, 'no_model_calls': True})
        return
    results, summary = read(root/'results.json'), read(root/'summary.json')
    assert len(results) == 720 and sum(len(r['rows']) for r in results) == 5760
    input_hash = hashlib.sha256((root/'results.json').read_bytes()).hexdigest()
    save(analysis/'status.json', {'status': 'analyzing_existing_results', 'no_model_calls': True})
    methods = [t['method'] for t in read(root/'metric_quadrant_tables.json')['tables']]
    cohorts = {'all720': results, 'new670': [r for r in results if int(r['case_id'].rsplit('-', 1)[1]) > 50],
               'first50': [r for r in results if int(r['case_id'].rsplit('-', 1)[1]) <= 50]}
    for name, subset in cohorts.items():
        target = analysis/name; target.mkdir(exist_ok=True)
        save(target/'selection.json', selection(subset, methods))
        if name == 'first50': continue
        inputs = target/'inputs'; inputs.mkdir(exist_ok=True)
        save(inputs/'results.json', subset)
        save(inputs/'summary.json', {'correctness': summary['correctness'], 'cases': len(subset)})
        save(inputs/'protocol.json', {'cohort': name, 'source': str(root), 'case_range': 'all' if name == 'all720' else '51-720',
            'source_results_sha256': input_hash, 'no_model_calls': True})
        save(inputs/'metric_quadrant_tables.json', read(root/'metric_quadrant_tables.json'))
        command = [protocol['plot_python'], str(analysis/'analyze_vlm_confidence_correlations.py'),
            '--source', str(inputs), '--out', str(target/'correlations')]
        with (target/'analysis.log').open('ab') as log: subprocess.run(command, stdout=log, stderr=log, check=True)
    document = '<!doctype html><meta charset="utf-8"><title>完整test置信度结果</title><style>body{max-width:1050px;margin:40px auto;font:16px/1.8 system-ui}li{margin:15px 0}</style><h1>MedThinkVQA 全test：720例 × 8次</h1><p>直接多图VQA，无Agent、无工具；全部13项指标。原始50例复用，新增670例独立汇总。参考正确性仍由Qwen对照标准诊断评估。</p><ul><li><a href="../report.html">全部病例、原始日志与四象限</a></li><li><a href="all720/correlations/report.html">全部720例：13项相关系数与拟合图</a> · <a href="all720/selection.json">配对选择收益</a></li><li><a href="new670/correlations/report.html">新增670例：13项相关系数与拟合图</a> · <a href="new670/selection.json">配对选择收益</a></li><li><a href="first50/selection.json">前50例探索队列的选择收益</a></li></ul><p>并列最高分按均匀选择取期望；随机参照使用同一有效候选池；区间按病例bootstrap。整组分布指标在病例内为常数，不能用于组内答案排序，零选择收益不构成反证。</p>'
    (analysis/'report.html').write_text(document)
    assert hashlib.sha256((root/'results.json').read_bytes()).hexdigest() == input_hash
    save(analysis/'status.json', {'status': 'completed', 'time': datetime.now(timezone.utc).isoformat(), 'no_model_calls': True,
        'cohorts': {name: len(rows) for name, rows in cohorts.items()}, 'source_results_unchanged': True})
    save(analysis/'checksums.json', {str(p.relative_to(analysis)): hashlib.sha256(p.read_bytes()).hexdigest() for p in analysis.rglob('*') if p.is_file() and p.name != 'checksums.json'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True); parser.add_argument('--analysis', type=Path, required=True)
    args = parser.parse_args()
    try: run(args.root.resolve(), args.analysis.resolve())
    except Exception as exc:
        save(args.analysis/'status.json', {'status': 'analysis_failed', 'error': f'{type(exc).__name__}: {exc}', 'no_model_calls': True})
        raise
