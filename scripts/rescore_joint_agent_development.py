"""Offline, uniform extraction audit for the matched joint-visual development.

Never generate an answer or adjudicate online. Existing consistent case/diagnosis
judgments may be reused; missing/conflicting verdicts form a separate repair queue.
"""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import re
import shutil
import unicodedata


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm(value):
    return ' '.join(unicodedata.normalize('NFKC', value or '').casefold().split())


def f1(prediction, reference):
    def tokens(value):
        return Counter(re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', value or '').lower()))
    p, r = tokens(prediction), tokens(reference)
    overlap = sum((p & r).values())
    return 2 * overlap / (sum(p.values()) + sum(r.values())) if overlap else 0.0


def run(master, out):
    master, out = Path(master).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1] / 'src/ama/diagnosis_extraction.py'
    shutil.copy2(source, out / 'frozen_diagnosis_extraction.py')
    shutil.copy2(__file__, out / Path(__file__).name)
    # dataclasses consults its module; use a separate frozen, registered name.
    import sys
    spec = importlib.util.spec_from_file_location('frozen_joint_rescoring_parser', out / 'frozen_diagnosis_extraction.py')
    parser = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parser
    spec.loader.exec_module(parser)
    assert parser.VERSION == 'explicit_diagnosis_v5'
    checksums = {}

    def tracked(path):
        path = Path(path)
        checksums[str(path)] = sha(path)
        return read(path)

    cases = tracked(master / 'cases.json')
    expected = {row['case_id'] for row in cases}
    assert len(expected) == 100
    methods = {}
    for arm in ('direct_vlm', 'agent_no_confidence', 'answer_mbr_agent'):
        path = master / 'arms' / arm / 'results.json'
        rows = tracked(path) if path.exists() else []
        assert len({r['case_id'] for r in rows}) == len(rows)
        assert all(r['case_id'] in expected for r in rows)
        for row in rows:
            local = master / 'arms' / arm / 'cases' / row['case_id'] / 'result.json'
            original = Path(row['original_result']) if row.get('original_result') else local
            assert original.exists()
            tracked(original)
            if row.get('original_result_sha256'):
                assert checksums[str(original)] == row['original_result_sha256']
        methods[arm] = rows

    # Keep every provenance, never resolve a conflict by choosing a favorable label.
    verdicts = {}
    def add(row, source):
        judge = row.get('judge') or {}
        if judge.get('status') == 'judged' and judge.get('score') in (0, 1) and row.get('prediction'):
            key = (row['case_id'], norm(row['prediction']))
            verdicts.setdefault(key, []).append({'judge': judge, 'source': source})

    prior = master / 'existing_canonical_verdicts.json'
    if prior.exists():
        for row in tracked(prior):
            add(row, str(prior))
    for arm, rows in methods.items():
        for row in rows:
            add(row, str(master / 'arms' / arm / 'results.json'))

    output, changes, jobs, summary = [], [], {}, {}
    for arm, rows in methods.items():
        current = []
        for row in rows:
            final = parser.recover_diagnosis(row.get('answer'))
            old = row.get('prediction') or ''
            failure = row.get('failure')
            normal = failure in (None, 'missing_final_diagnosis')
            prediction = final.answer if final and normal else ''
            score = f1(prediction, row.get('reference')) if prediction else 0.0
            key = (row['case_id'], norm(prediction))
            candidates = verdicts.get(key, []) if prediction else []
            labels = {r['judge']['score'] for r in candidates}
            if prediction and len(labels) == 1:
                judge = {**candidates[0]['judge'], 'offline_reuse': True}
                provenance = [r['source'] for r in candidates]
            elif prediction:
                job_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()
                job = jobs.setdefault(job_id, {'id': job_id, 'case_id': row['case_id'], 'prediction': prediction,
                    'reason': 'conflicting_existing_verdicts' if len(labels) > 1 else 'no_valid_existing_verdict',
                    'methods': [], 'existing_verdicts': candidates})
                job['methods'].append(arm)
                judge = {'status': 'pending_judgment', 'score': None}
                provenance = []
            else:
                judge = {'status': 'no_scorable_final' if normal else 'infrastructure_incomplete', 'score': None}
                provenance = []
            item = {**row, 'method': arm, 'original_prediction': old, 'original_f1': row.get('f1'),
                'original_judge': row.get('judge'), 'original_failure': failure,
                'prediction': prediction, 'f1': score, 'judge': judge,
                'extraction': asdict(final) if final and normal else None,
                'parser_version': parser.VERSION, 'normal_output': normal,
                'judgment_sources': provenance}
            if norm(old) != norm(prediction):
                changes.append({'method': arm, 'case_id': row['case_id'], 'before': old, 'after': prediction,
                    'original_failure': failure, 'extraction': item['extraction'], 'new_judge_status': judge['status']})
            current.append(item)
        output.extend(current)
        scorable = [r for r in current if r['prediction']]
        judged = [r for r in scorable if r['judge']['status'] == 'judged']
        correct = sum(r['judge']['score'] for r in judged)
        missing = len(scorable) - len(judged)
        complete_generation = len(rows) == len(expected) and all(r['normal_output'] for r in current)
        complete_scores = complete_generation and not missing
        summary[arm] = {'expected': len(expected), 'recorded_results': len(rows),
            'normal_outputs': sum(r['normal_output'] for r in current), 'scorable_final_diagnoses': len(scorable),
            'infra_incomplete': sum(not r['normal_output'] for r in current),
            'not_recorded': len(expected) - len(rows), 'judged_scorable': len(judged),
            'correct_existing_verdicts': correct, 'pending_judgments': missing,
            'full_cohort_pass_at_1': correct / len(expected) if complete_scores else None,
            'complete_generation': complete_generation,
            'full_cohort_score_bounds_pending_judgment': [correct / len(expected), (correct + missing) / len(expected)]
                if complete_generation else None,
            'mean_f1_full_cohort': sum(r['f1'] for r in current) / len(expected) if complete_generation else None,
            'warning': None if complete_scores else 'Incomplete generation or pending judges: no final method accuracy claim.'}
    assert all(sha(path) == digest for path, digest in checksums.items())
    write(out / 'source_checksums.json', checksums)
    write(out / 'results.json', output)
    write(out / 'changes.json', changes)
    write(out / 'pending_judgments.json', list(jobs.values()))
    write(out / 'summary.json', {'methods': summary, 'parser_version': parser.VERSION,
        'changes': len(changes), 'pending_judgment_jobs': len(jobs), 'all_source_sha256_unchanged': True,
        'network_calls': 0, 'diagnoses_generated': 0, 'validation_used': False})
    write(out / 'manifest.json', {'created_at': datetime.now(timezone.utc).isoformat(),
        'master': str(master), 'parser_sha256': sha(out / 'frozen_diagnosis_extraction.py'),
        'scope': 'Uniform three-arm offline diagnosis extraction, unchanged outputs, no new judgments or diagnoses.',
        'judgment_rule': 'Reuse consistent valid verdicts only for the same case and normalized diagnosis. Never infer correctness from F1. Pending repair is explicit.',
        'outage_rule': 'Incomplete infrastructure results do not imply final method accuracy; all original failures and files preserved.'})
    rows = []
    for name, v in summary.items():
        bounds = v['full_cohort_score_bounds_pending_judgment']
        value = f"{v['full_cohort_pass_at_1']:.1%}" if v['full_cohort_pass_at_1'] is not None else (
            f'{bounds[0]:.1%}–{bounds[1]:.1%}（待补判）' if bounds else '连接中断，暂不报告')
        metric = f"{v['mean_f1_full_cohort']:.4f}" if v['mean_f1_full_cohort'] is not None else '—'
        rows.append(f'<tr><td>{html.escape(name)}</td><td>{v["normal_outputs"]}/100</td>'
            f'<td>{v["scorable_final_diagnoses"]}</td><td>{v["pending_judgments"]}</td><td>{value}</td><td>{metric}</td></tr>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>联合读图对照：离线解析核查</title>
<style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#24344c}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.notice{background:#fff0cf;padding:16px}</style>
<h1>联合读图对照：离线解析核查</h1><p class="notice">仅解析已有最终正文，不调用模型、不重跑诊断。两个实例连接中断，MBR组未完成，暂不能计算其完整准确率。200例独立验证集未使用。</p>
<p>三个组统一采用 explicit_diagnosis_v5：明确 Final diagnosis 字段优先于临时诊断标题；同级最终字段冲突仍拒绝提取。原始记录保留。</p>
<table><tr><th>方法</th><th>正常正文</th><th>可提取诊断</th><th>待裁判</th><th>完整100例 pass@1</th><th>完整100例 F1</th></tr>''' + ''.join(rows) + '''</table>
<p>这里的区间仅表示未决裁判分别判0／1时的计数范围，并非统计置信区间。连接中断样本不用于判断方法准确率，也不将部分病例当成完整结果。</p>
<h2>解析变更</h2><pre>''' + html.escape(json.dumps(changes, ensure_ascii=False, indent=2)) + '''</pre>
<p><a href="summary.json">汇总</a> · <a href="results.json">逐例结果</a> · <a href="pending_judgments.json">待补判清单</a> · <a href="source_checksums.json">未变更原始文件SHA</a></p></html>'''
    (out / 'index.html').write_text(page)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--master', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(run(a.master, a.out), ensure_ascii=False))
