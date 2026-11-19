#!/usr/bin/env python3
"""Offline patient-level confidence/accuracy correlations and scientific figures."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SEED = 20261027
ENGLISH = {
    'token_geomean': 'Mean token probability', 'token_min': 'Minimum token probability',
    'token_entropy_lower_bound_confidence': 'Token entropy proxy (top-5)',
    'verbal_probability': 'Self-reported correctness probability',
    'evidence_sufficiency_proxy': 'Self-reported evidence sufficiency',
    'p_true_balanced': 'Balanced P(True)', 'lexical_support_loo': 'Lexical leave-one-out support',
    'semantic_support_loo': 'Semantic leave-one-out support',
    'embedding_support_loo': 'Embedding soft support',
    'lexical_entropy_confidence': 'Lexical concentration: exp(-H)',
    'semantic_entropy_confidence': 'Semantic concentration: exp(-H)',
    'semantic_modal_mass': 'Semantic modal mass', 'lexical_modal_mass': 'Lexical modal mass',
}


def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def points_for(results, method, *, paired=False, complete_only=False, case_ids=None):
    points = []
    for result in sorted(results, key=lambda r: r['case_id']):
        if case_ids is not None and result['case_id'] not in case_ids: continue
        answers = result['rows']
        valid_score = lambda a: type(a.get('scores', {}).get(method)) in (int, float) and np.isfinite(a['scores'][method])
        valid_label = lambda a: type(a.get('correct')) is int and a['correct'] in (0, 1)
        scored = [a for a in answers if valid_score(a)]
        labeled = [a for a in answers if valid_label(a)]
        joined = [a for a in answers if valid_score(a) and valid_label(a)]
        if paired: scored = labeled = joined
        if complete_only and (len(scored) != 8 or len(labeled) != 8): continue
        if not scored or not labeled: continue
        points.append({'case_id': result['case_id'], 'method': method,
                       'confidence': float(np.mean([a['scores'][method] for a in scored])),
                       'accuracy': sum(a['correct'] for a in labeled)/len(labeled),
                       'correct': sum(a['correct'] for a in labeled), 'labeled': len(labeled),
                       'confidence_samples': len(scored), 'paired_valid_samples': len(joined),
                       'complete_eight': len(scored) == 8 and len(labeled) == 8})
    return points


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3: return None
    a, b = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(np.dot(a, b)/denominator, -1, 1)) if denominator > 1e-15 else None


def basic(points):
    x = np.array([p['confidence'] for p in points], dtype=float)
    y = np.array([p['accuracy'] for p in points], dtype=float)
    r = correlation(x, y)
    rho = correlation(rankdata(x), rankdata(y)) if len(points) else None
    xc, yc = (x-x.mean(), y-y.mean()) if len(points) else (x, y)
    variance = np.dot(xc, xc) if len(points) else 0
    slope = float(np.dot(xc, yc)/variance) if len(points) >= 3 and variance > 1e-15 else None
    intercept = float(y.mean()-slope*x.mean()) if slope is not None else None
    return {'n_cases': len(points), 'pearson_r': r, 'spearman_rho': rho,
            'slope': slope, 'intercept': intercept, 'r_squared': r*r if r is not None else None,
            'complete_eight_cases': sum(p['complete_eight'] for p in points)}


def row_correlations(x, y):
    a, b = x-x.mean(axis=1, keepdims=True), y-y.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(a*a, axis=1)*np.sum(b*b, axis=1))
    return np.divide(np.sum(a*b, axis=1), denominator, out=np.full(len(x), np.nan), where=denominator > 1e-15)


def interval(values):
    values = np.asarray(values); valid = values[np.isfinite(values)]
    return {'low': float(np.quantile(valid, .025)) if len(valid) else None,
            'high': float(np.quantile(valid, .975)) if len(valid) else None,
            'valid_resamples': len(valid)}


def analyze(points, *, permutations=10000, bootstraps=5000, seed=SEED):
    result = basic(points); n = len(points)
    if n < 3: return result
    x = np.array([p['confidence'] for p in points]); y = np.array([p['accuracy'] for p in points])
    rng = np.random.default_rng(seed)
    shuffled_indices = np.argsort(rng.random((permutations, n)), axis=1)
    for key, a, b in [('pearson', x, y), ('spearman', rankdata(x), rankdata(y))]:
        observed = result['pearson_r' if key == 'pearson' else 'spearman_rho']
        null = row_correlations(np.broadcast_to(a, (permutations, n)), b[shuffled_indices])
        valid = null[np.isfinite(null)]
        result[key+'_permutation_p'] = (1+int(np.sum(np.abs(valid) >= abs(observed)-1e-14)))/(len(valid)+1) if observed is not None and len(valid) else None
    indices = rng.integers(0, n, size=(bootstraps, n))
    xb, yb = x[indices], y[indices]
    result['pearson_case_bootstrap_95'] = interval(row_correlations(xb, yb))
    result['spearman_case_bootstrap_95'] = interval(row_correlations(rankdata(xb, axis=1), rankdata(yb, axis=1)))
    xc, yc = xb-xb.mean(axis=1, keepdims=True), yb-yb.mean(axis=1, keepdims=True)
    variance = np.sum(xc*xc, axis=1)
    slopes = np.divide(np.sum(xc*yc, axis=1), variance, out=np.full(bootstraps, np.nan), where=variance > 1e-15)
    intercepts = yb.mean(axis=1)-slopes*xb.mean(axis=1)
    result['slope_case_bootstrap_95'] = interval(slopes)
    result['intercept_case_bootstrap_95'] = interval(intercepts)
    grid = np.linspace(float(x.min()), float(x.max()), 100)
    fit_valid = np.isfinite(slopes)
    prediction = intercepts[fit_valid, None]+slopes[fit_valid, None]*grid
    if len(prediction):
        result['fit_band'] = {'x': grid.tolist(), 'low': np.quantile(prediction, .025, axis=0).tolist(),
                              'high': np.quantile(prediction, .975, axis=0).tolist(),
                              'type': 'Pointwise percentile bootstrap interval for the fitted mean; not an individual prediction interval.'}
    result['permutations'] = permutations; result['bootstraps'] = bootstraps; result['seed'] = seed
    return result


def bh_adjust(values):
    output = [None]*len(values)
    order = sorted((i for i, p in enumerate(values) if p is not None), key=lambda i: values[i])
    running = 1.
    for position in range(len(order)-1, -1, -1):
        i = order[position]; running = min(running, values[i]*len(order)/(position+1))
        output[i] = float(running)
    return output


def chart(ax, points, result, method, *, compact=False):
    blue, orange = '#2463a4', '#d18121'
    for complete, color, marker, label in [(True, blue, 'o', '8 scores + 8 labels'),
                                           (False, orange, '^', 'Partial valid observations')]:
        subset = [p for p in points if p['complete_eight'] == complete]
        if subset:
            ax.scatter([p['confidence'] for p in subset], [p['accuracy'] for p in subset],
                       s=25 if compact else 46, c=color, marker=marker, alpha=.62,
                       edgecolor='white', linewidth=.45, label=label, zorder=3)
    if result.get('slope') is not None:
        grid = np.array(result['fit_band']['x'])
        ax.fill_between(grid, result['fit_band']['low'], result['fit_band']['high'], color=blue, alpha=.14, linewidth=0, zorder=1)
        ax.plot(grid, result['intercept']+result['slope']*grid, color='#223a54', linewidth=1.6, zorder=2, label='OLS fit + 95% bootstrap band')
    def f(value): return 'NA' if value is None else f'{value:.3f}'
    text = 'n = '+str(result['n_cases'])+' | Pearson r = '+f(result['pearson_r'])+' | Spearman rho = '+f(result['spearman_rho'])
    if not compact and result.get('slope') is not None:
        text += f"\ny = {result['slope']:.3f} x {result['intercept']:+.3f}; R2 = {f(result['r_squared'])}"
    if not compact:
        for p in sorted(points, key=lambda p: (-p['accuracy'], p['case_id']))[:3]:
            ax.annotate(p['case_id'].rsplit('-', 1)[-1].lstrip('0') or '0', (p['confidence'], p['accuracy']),
                        xytext=(5, 7), textcoords='offset points', fontsize=9, color='#253b50')
        ax.legend(loc='upper right', frameon=False, fontsize=8)
    values = [p['confidence'] for p in points]
    if values:
        low, high = min(values), max(values); pad = max((high-low)*.06, .015)
        ax.set_xlim(max(0, low-pad), min(1, high+pad))
    ax.set_ylim(-.055, 1.06)
    ax.set_title(ENGLISH[method]+'\n'+text, fontsize=9 if compact else 12, pad=12)
    ax.set_xlabel('Mean confidence / proxy score (raw units)', fontsize=8 if compact else 10)
    ax.set_ylabel('Empirical diagnostic accuracy', fontsize=8 if compact else 10)
    ax.grid(True, color='#e4e9ef', linewidth=.7); ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=8 if compact else 9)


def make_report(out, source, results, points, names, protocol):
    def f(v): return '—' if v is None else f'{v:.3f}'
    def ci(v): return '['+f(v.get('low'))+', '+f(v.get('high'))+']'
    rows = []
    for result in results:
        m = result['method']
        rows.append('<tr><td><a href="#'+m+'">'+html.escape(names[m])+'</a></td><td>'+str(result['n_cases'])+'</td><td>'+f(result['pearson_r'])+'</td><td>'+ci(result['pearson_case_bootstrap_95'])+'</td><td>'+f(result['spearman_rho'])+'</td><td>'+ci(result['spearman_case_bootstrap_95'])+'</td><td>'+f(result.get('spearman_fdr_q'))+'</td><td>'+f(result['r_squared'])+'</td></tr>')
    cards = []
    for result in results:
        m = result['method']; complete = result['complete_eight_sensitivity']; paired = result['paired_valid_sensitivity']
        case_rows = ''.join('<tr><td>'+p['case_id']+'</td><td>'+f(p['confidence'])+'</td><td>'+f(p['accuracy'])+'</td><td>'+str(p['confidence_samples'])+'/8</td><td>'+str(p['correct'])+'/'+str(p['labeled'])+'</td></tr>' for p in points[m])
        cards.append('<section id="'+m+'"><h2>'+html.escape(names[m])+'</h2><p><code>'+m+'</code></p><img loading="lazy" src="plots/'+m+'.png" alt="'+html.escape(names[m])+'散点和拟合"><p><a href="plots/'+m+'.png">PNG</a> · <a href="plots/'+m+'.svg">SVG矢量图</a> · <a href="plots/'+m+'.pdf">PDF</a></p>'+
                     '<p>完整8分数＋8标签子集：n='+str(complete['n_cases'])+'，Pearson '+f(complete['pearson_r'])+'，Spearman '+f(complete['spearman_rho'])+'。同次回答配对有效后重聚合：n='+str(paired['n_cases'])+'，Pearson '+f(paired['pearson_r'])+'，Spearman '+f(paired['spearman_rho'])+'。</p>'+
                     '<details><summary>查看全部病例点及有效次数</summary><table><tr><th>病例</th><th>原始平均分数</th><th>经验正确率</th><th>有效分数</th><th>判对/有效标签</th></tr>'+case_rows+'</table></details></section>')
    doc = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>VLM置信度与正确率：相关与拟合</title><style>body{max-width:1250px;margin:32px auto;padding:0 20px;font:15px/1.75 system-ui;color:#20354b;background:#f4f7fa}section{background:white;padding:24px;margin:24px 0;border-radius:12px}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;border-bottom:1px solid #dae2eb;text-align:left}th{background:#edf2f7}a{color:#235c95}code{background:#edf2f7}details{margin:15px 0}</style>'+
          '<h1>MedThinkVQA × Qwen3.5：置信度与经验正确率</h1><p>'+str(protocol['cases'])+'例直接多图VQA，每例计划8次；13个metric各一张散点图。仅分析已有结果，未调用模型。</p>'+
          '<section><h2>统计口径</h2><p>每个点代表一个病例。横轴为该病例该指标有效分数的均值；纵轴为判对次数÷有效参考裁判次数。使用连续原始数值，不切高低区间，不使用中位数或极值中点。Min–max归一化不会改变这里的Pearson/Spearman相关系数，故展示可解释的原始尺度。</p>'+
          '<p>蓝色圆点：8分数＋8标签均完整；橙色三角：存在缺失、按实际有效次数计算。没有人为抖动，重叠点保留原位置；标注编号为每个指标中正确率最高的3例。直线为含截距的OLS描述性拟合，阴影为按病例bootstrap的95%拟合均值区间，不是单个病例的预测区间。拟合不外推到观测分数范围之外。</p>'+
          '<p>Pearson衡量线性关系，Spearman使用平均秩处理同分，衡量单调关系。95%相关区间按病例重采样'+str(protocol['bootstraps'])+'次；双侧p值来自'+str(protocol['permutations'])+'次病例间随机置换；对13指标×两种相关共26个检验做BH-FDR校正。不能把400次重复回答当400名独立患者。</p>'+
          '<p>参考裁判同为Qwen，正确性标签不是独立临床专家标注。'+str(protocol['zero_accuracy_cases'])+'例的现有有效标签均未判对；离群点、同分与缺失会影响相关估计。完整样本、同次配对样本及全部指标共同'+str(len(protocol['common_cases']))+'例的敏感性结果保存在JSON中。</p></section>'+
          '<section><h2>13项总览</h2><div style="overflow:auto"><table><tr><th>指标</th><th>病例数</th><th>Pearson r</th><th>95%区间</th><th>Spearman ρ</th><th>95%区间</th><th>Spearman FDR q</th><th>拟合R²</th></tr>'+''.join(rows)+'</table></div><p><a href="correlations.csv">相关系数CSV</a> · <a href="correlations.json">完整统计JSON</a> · <a href="points.csv">全部病例点CSV</a> · <a href="protocol.json">分析定义</a></p><img src="overview.png" alt="13个指标散点图总览"></section>'+''.join(cards)+'</html>')
    (out/'report.html').write_text(doc)


def run(source, out, *, permutations=10000, bootstraps=5000):
    source, out = source.resolve(), out.resolve()
    if out.exists(): raise ValueError('Use a fresh analysis directory')
    out.mkdir(parents=True); (out/'plots').mkdir()
    inputs = [source/'results.json', source/'summary.json', source/'protocol.json', source/'metric_quadrant_tables.json']
    checks = {str(p): sha(p) for p in inputs}
    raw = read(source/'results.json'); summary = read(source/'summary.json')
    names = {t['method']: t['name'] for t in read(source/'metric_quadrant_tables.json')['tables']}
    methods = list(names)
    points = {m: points_for(raw, m) for m in methods}
    common_ids = set.intersection(*(set(p['case_id'] for p in ps) for ps in points.values()))
    results = []
    for m in methods:
        result = {'method': m, 'name': names[m], **analyze(points[m], permutations=permutations, bootstraps=bootstraps)}
        result['complete_eight_sensitivity'] = basic(points_for(raw, m, complete_only=True))
        result['paired_valid_sensitivity'] = basic(points_for(raw, m, paired=True))
        result['common_case_sensitivity'] = basic(points_for(raw, m, case_ids=common_ids))
        results.append(result)
    p_values = [r.get(kind+'_permutation_p') for r in results for kind in ['pearson', 'spearman']]
    q_values = bh_adjust(p_values)
    for i, result in enumerate(results):
        result['pearson_fdr_q'], result['spearman_fdr_q'] = q_values[2*i:2*i+2]
    protocol = {'created_at': datetime.now(timezone.utc).isoformat(), 'source': str(source),
                'cases': len(raw), 'zero_accuracy_cases': sum(any(type(a.get('correct')) is int and a['correct'] in (0, 1) for a in r['rows']) and not any(a.get('correct') == 1 for a in r['rows']) for r in raw),
                'sampling_unit': 'one patient/case, not one repeated answer',
                'x': 'mean of available original confidence scores per case',
                'y': 'correct / available reference labels per case', 'score_or_accuracy_imputation': False,
                'cut_high_low': False, 'normalization': 'None in primary correlation plots; positive affine min-max scaling leaves r and rho invariant.',
                'regression': 'Unweighted ordinary least squares with intercept; descriptive, no extrapolation, no clipping as probabilities.',
                'permutations': permutations, 'bootstraps': bootstraps, 'seed': SEED,
                'confidence_intervals': 'Case bootstrap percentile 95%; fit band is pointwise for fitted mean, not a prediction interval.',
                'multiple_comparisons': 'BH across all 26 Pearson/Spearman permutation tests',
                'common_cases': sorted(common_ids), 'sensitivity_checks': ['complete eight scores and eight labels', 'same-sample valid pairing before case aggregation', 'common cases across all 13 metrics'],
                'reference_judge': summary['correctness'], 'no_model_calls': True,
                'packages': {name: importlib.metadata.version(name) for name in ['numpy', 'scipy', 'matplotlib']}}
    save(out/'protocol.json', protocol); save(out/'correlations.json', results); save(out/'points.json', points)
    save(out/'source_checksums.json', checks)
    import csv
    with (out/'correlations.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        keys = ['method', 'name', 'n_cases', 'pearson_r', 'pearson_permutation_p', 'pearson_fdr_q',
                'spearman_rho', 'spearman_permutation_p', 'spearman_fdr_q', 'slope', 'intercept', 'r_squared', 'complete_eight_cases']
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader()
        writer.writerows({key: r.get(key) for key in keys} for r in results)
    with (out/'points.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        keys = list(next(iter(points.values()))[0]); writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader()
        writer.writerows(p for rows in points.values() for p in rows)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titleweight': 'semibold',
                         'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'svg.fonttype': 'none'})
    for result in results:
        m = result['method']; fig, ax = plt.subplots(figsize=(7.8, 5.7), layout='constrained')
        chart(ax, points[m], result, m)
        fig.text(.5, -.015, 'One point per case; no jitter. Orange marks incomplete observations. Diagnostic labels: reference-guided Qwen judge.',
                 ha='center', fontsize=8, color='#526475')
        for extension in ['png', 'svg', 'pdf']:
            fig.savefig(out/'plots'/f'{m}.{extension}', dpi=190, bbox_inches='tight')
        plt.close(fig)
    fig, axes = plt.subplots(4, 4, figsize=(19, 16), layout='constrained')
    for ax, result in zip(axes.flat, results): chart(ax, points[result['method']], result, result['method'], compact=True)
    for ax in list(axes.flat)[len(results):]: ax.set_visible(False)
    fig.suptitle('MedThinkVQA / Qwen3.5-9B: confidence vs empirical diagnostic accuracy\nOne point per case; OLS with case-bootstrap 95% band', fontsize=17)
    for extension in ['png', 'svg', 'pdf']: fig.savefig(out/f'overview.{extension}', dpi=180, bbox_inches='tight')
    plt.close(fig)
    make_report(out, source, results, points, names, protocol)
    shutil.copy2(__file__, out/'analysis_source.py')
    assert all(sha(p) == digest for p, digest in checks.items())
    save(out/'validation.json', {'source_files_unchanged': True, 'no_model_calls': True, 'methods': len(results),
                               'primary_case_points': {m: len(points[m]) for m in methods}, 'common_case_count': len(common_ids),
                               'all_figures_created': all((out/'plots'/f'{m}.{ext}').exists() for m in methods for ext in ['png', 'svg', 'pdf'])})
    save(out/'checksums.json', {str(p.relative_to(out)): sha(p) for p in out.rglob('*') if p.is_file() and p.name != 'checksums.json'})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--permutations', type=int, default=10000)
    parser.add_argument('--bootstraps', type=int, default=5000); args = parser.parse_args()
    results = run(args.source, args.out, permutations=args.permutations, bootstraps=args.bootstraps)
    for r in results:
        print(json.dumps({key: r.get(key) for key in ['method', 'n_cases', 'pearson_r', 'spearman_rho', 'slope', 'r_squared', 'pearson_fdr_q', 'spearman_fdr_q']}))


if __name__ == '__main__': main()
