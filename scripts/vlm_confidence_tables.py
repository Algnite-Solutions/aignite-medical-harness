"""Presentation-only four-quadrant tables and explicit missing-data accounting."""
import csv
import html
import io
import json
from pathlib import Path

KEYS = ('high_confidence_low_accuracy', 'low_confidence_high_accuracy',
        'high_confidence_high_accuracy', 'low_confidence_low_accuracy')
LABELS = ('高置信·低正确率', '低置信·高正确率', '高置信·高正确率', '低置信·低正确率')


def independence_baseline(counts):
    n = sum(counts.values())
    high_c = counts['high_confidence_low_accuracy']+counts['high_confidence_high_accuracy']
    low_c = counts['low_confidence_high_accuracy']+counts['low_confidence_low_accuracy']
    high_a = counts['low_confidence_high_accuracy']+counts['high_confidence_high_accuracy']
    low_a = counts['high_confidence_low_accuracy']+counts['low_confidence_low_accuracy']
    products = {'high_confidence_low_accuracy': high_c*low_a,
                'low_confidence_high_accuracy': low_c*high_a,
                'high_confidence_high_accuracy': high_c*high_a,
                'low_confidence_low_accuracy': low_c*low_a}
    expected = {key: value/n if n else None for key, value in products.items()}
    return {'assigned_cases': n, 'high_confidence_cases': high_c, 'low_confidence_cases': low_c,
            'high_accuracy_cases': high_a, 'low_accuracy_cases': low_a, 'expected_counts': expected,
            'excess_over_expected': {key: counts[key]-value if value is not None else None for key, value in expected.items()},
            'null': 'Independent random pairing with observed high/low margins fixed; expected cell count = row total times column total divided by assigned cases.',
            'not_uniform': 'Four equal expected cells require both margins to be balanced. Min-max normalization and a range-midpoint split do not guarantee balanced margins.'}


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n'); tmp.replace(path)


def missing_label_reason(answer):
    if answer.get('correct') in (0, 1): return None
    if not answer.get('answer'):
        error = answer.get('sample_error', {}).get('error', '')
        if 'No final content' in error: return 'VQA仅有reasoning，没有最终正文'
        if 'No explicit' in error: return 'VQA没有明确、唯一的最终诊断字段'
        if 'truncated' in error: return 'VQA生成被截断'
        return 'VQA未取得可评分诊断：'+error
    judge = answer.get('reference_judge', {})
    if judge.get('value', {}).get('requires_review'): return '参考裁判标为needs_review，需进一步核查'
    error = judge.get('error', '')
    if 'truncated' in error: return '参考裁判输出截断，诊断本身已保存'
    return '参考裁判未返回有效标签：'+(error or judge.get('status', 'unknown'))


def missing_score_reason(answer, method, result):
    if answer.get('scores', {}).get(method) is not None: return None
    if not answer.get('answer'): return '没有可测量的最终诊断，故该项分数缺失'
    if method.startswith('semantic_') and result.get('distribution') is None:
        return '语义聚类输出未通过结构/完整性校验，未得到有效类别划分'
    if method.startswith('token_'): return '最终诊断与返回token/logprobs未能可靠对齐'
    if method in ('verbal_probability', 'evidence_sufficiency_proxy'):
        error = answer.get('self_assessment', {}).get('error', '')
        if 'truncated' in error: return '自评分输出截断'
        return '没有明确、可解析的该项自报数值（已应用离线宽容解析）'
    if method == 'p_true_balanced': return 'P(True)缺少有效标签概率或二分类响应'
    if method == 'embedding_support_loo': return '诊断embedding或软支持度测量缺失'
    return '该指标测量缺失'


def table_data(summary, results, names):
    lookup = {r['case_id']: r for r in results}; output = []
    for method, quadrant in summary['quadrants'].items():
        missing = []; categories = {'label_only': 0, 'score_only': 0, 'both': 0}
        for row in quadrant['cases']:
            if not row['quadrant'].startswith('unassigned'): continue
            result = lookup[row['case_id']]
            labels = [{'sample': a['sample'], 'reason': reason} for a in result['rows']
                      if (reason := missing_label_reason(a)) is not None]
            scores = [{'sample': a['sample'], 'reason': reason} for a in result['rows']
                      if (reason := missing_score_reason(a, method, result)) is not None]
            category = 'both' if labels and scores else 'label_only' if labels else 'score_only'
            categories[category] += 1
            missing.append({'case_id': row['case_id'], 'correctness_labels': row['labeled'],
                            'confidence_scores': row['confidence_samples'], 'category': category,
                            'missing_labels': labels, 'missing_scores': scores})
        if sum(quadrant['counts'].values())+quadrant['unassigned'] != len(results):
            raise ValueError('Quadrant counts do not cover all completed cases')
        if sum(categories.values()) != quadrant['unassigned']:
            raise ValueError('Missing-data categories must be disjoint and complete')
        output.append({'method': method, 'name': names[method], 'confidence_threshold': quadrant['confidence_threshold'],
                       'accuracy_threshold': quadrant['accuracy_threshold'], 'completed_cases': len(results),
                       'assigned_cases': sum(quadrant['counts'].values()), 'counts': quadrant['counts'],
                       'unassigned': quadrant['unassigned'], 'unassigned_categories': categories,
                       'unassigned_cases': missing,
                       'normalized': quadrant.get('rule_version') in ('minmax_midrange_available_v1', 'minmax_median_available_v1'),
                       'split_rule': 'median' if quadrant.get('rule_version') == 'minmax_median_available_v1' else 'midrange',
                       'confidence_normalization': quadrant.get('confidence_normalization'),
                       'accuracy_normalization': quadrant.get('accuracy_normalization'),
                       'partial_assigned': quadrant.get('partial_assigned', 0),
                       'independence_baseline': independence_baseline(quadrant['counts']),
                       'case_ids': {k: [r['case_id'] for r in quadrant['cases'] if r['quadrant'] == k] for k in KEYS}})
    return output


def render_tables(tables, total=50):
    esc = html.escape
    normalized = bool(tables and tables[0].get('normalized'))
    def number(v): return '尚无可用阈值' if v is None else f'{v:.4f}'
    def expected_number(v): return '—' if v is None else f'{v:.2f}'
    def observed_expected(t, key):
        return str(t['counts'][key])+' / '+expected_number(t['independence_baseline']['expected_counts'][key])
    headers = ''.join('<th>'+name+'</th>' for name in LABELS)
    overview = ''.join('<tr><td><a href="#matrix-'+t['method']+'">'+esc(t['name'])+'</a></td>'+''.join(
        '<td>'+observed_expected(t, k)+'</td>' for k in KEYS)+'<td>'+str(t['unassigned'])+'</td></tr>' for t in tables)
    median_split = bool(tables and tables[0].get('split_rule') == 'median')
    if median_split:
        policy = '<p>每格为<strong>病例数</strong>。病例置信均值和病例正确率分别作Min–max归一化，并按<strong>各自分布的中位数</strong>划分：高&gt;中位数，低≤中位数。归一化后的中位数不一定是0.5。同值不拆，故高低组不保证人数相等。</p><p>病例均值按有效分数次数计算，正确率=判对数/有效标签数；不足8次仍纳入并保留实际次数。只有某轴完全没有有效值才待核查。原始分数、AUROC/Brier/ECE不变。</p>'
    elif normalized:
        policy = '<p>每格为<strong>病例数</strong>。病例置信均值和病例正确率分别作Min–max归一化：<code>z=(x-min)/(max-min)</code>；原始分界为<code>(min+max)/2</code>，归一化后为0.5。<strong>相对高&gt;0.5，相对低≤0.5；不使用中位数。</strong>同值不拆组，四格数量不保证相等。</p><p>病例均值按有效分数次数计算，病例正确率=判对数/有效标签数；不足8次仍纳入，并显示实际次数。只有某一轴完全没有有效值才待核查。归一化仅用于分组和图表，原始分数与AUROC/Brier/ECE计算不变。</p>'
    else:
        policy = '<p>每格为<strong>病例数</strong>。高正确率≥4/8；高置信度≥该指标病例平均分的中位数。等于阈值归高组。每张表的四格＋待核查＝已完成病例数；尚未完成的病例另计。</p><p>“待核查”表示未拿到全部8个有效正确性标签或全部8个该指标分数。</p>'
    parts = ['<section id="all-metric-quadrants"><h2>全部13个指标的四象限表</h2>', policy,
             '<p><strong>以下每格为“实际病例数 / 独立随机期望病例数”。</strong>随机参照保持该指标实际的高低置信与高低正确率数量不变，只随机配对两轴；期望=<code>该行合计×该列合计÷有效分组病例数</code>。四格随机各占25%还要求两个轴的高低数量各占一半。归一化是缩放，不会让原分布变均匀。</p>',
             '<p><a href="metric_quadrant_tables.csv">下载四象限计数CSV</a> · <a href="metric_quadrant_tables.json">完整计数及缺失原因JSON</a></p>',
             '<div style="overflow-x:auto"><table><tr><th>指标</th>'+headers+'<th>待核查</th></tr>'+overview+'</table></div>']
    for table in tables:
        c = table['counts']; pending = max(0, total-table['completed_cases']); categories = table['unassigned_categories']
        high_label = '相对高正确率（&gt;中位数）' if median_split else '相对高正确率（归一化&gt;0.5）' if normalized else '高正确率（≥4/8）'
        low_label = '相对低正确率（≤中位数）' if median_split else '相对低正确率（归一化≤0.5）' if normalized else '低正确率（&lt;4/8）'
        parts.extend(['<article id="matrix-'+table['method']+'" style="border-top:2px solid #e1e7ef;margin-top:24px;padding-top:12px">',
                      '<h3>'+esc(table['name'])+'</h3><p><code>'+table['method']+'</code>；高置信分界：'+number(table['confidence_threshold'])+'</p>',
                      '<table><tr><th>置信度＼正确率</th><th>'+high_label+'</th><th>'+low_label+'</th></tr>',
                      '<tr><th>高置信度</th><td>'+observed_expected(table, 'high_confidence_high_accuracy')+'</td><td>'+observed_expected(table, 'high_confidence_low_accuracy')+'</td></tr>',
                      '<tr><th>低置信度</th><td>'+observed_expected(table, 'low_confidence_high_accuracy')+'</td><td>'+observed_expected(table, 'low_confidence_low_accuracy')+'</td></tr></table>',
                      '<p>已完成 '+str(table['completed_cases'])+'/'+str(total)+'；已分组 '+str(table['assigned_cases'])+'；待核查 '+str(table['unassigned'])+'；尚在运行/未完成 '+str(pending)+'。</p>',
                      '<p>待核查的互斥分类：仅缺正确性标签 '+str(categories['label_only'])+'；仅缺该项分数 '+str(categories['score_only'])+'；两者都缺 '+str(categories['both'])+'。</p>'])
        baseline = table['independence_baseline']
        parts.append('<p>当前边际数量：高置信 '+str(baseline['high_confidence_cases'])+'、低置信 '+str(baseline['low_confidence_cases'])+'；高正确率 '+str(baseline['high_accuracy_cases'])+'、低正确率 '+str(baseline['low_accuracy_cases'])+'。随机期望按这组数量计算，不固定为25%。</p>')
        if normalized:
            cs, acs = table['confidence_normalization'], table['accuracy_normalization']
            if median_split:
                parts.append('<p>原始置信分数中位数 '+number(cs['raw_median'])+'（归一化后 '+number(cs['normalized_threshold'])+'）；原始正确率中位数 '+number(acs['raw_median'])+'（归一化后 '+number(acs['normalized_threshold'])+'）。已纳入但有效次数不足8的病例：'+str(table['partial_assigned'])+'。</p>')
            else:
                parts.append('<p>原始置信分数范围 ['+number(cs['min'])+', '+number(cs['max'])+']，中点 '+number(cs['raw_midpoint'])+'；原始病例正确率范围 ['+number(acs['min'])+', '+number(acs['max'])+']，中点 '+number(acs['raw_midpoint'])+'。已纳入但有效次数不足8的病例：'+str(table['partial_assigned'])+'。</p>')
            if cs['constant'] or acs['constant']:
                parts.append('<p><strong>存在全同值分布：该轴无区分度，统一归一化为0.5，并按等值规则归低区间。</strong></p>')
        for key, label in zip(KEYS, LABELS):
            cases = ', '.join(cid.rsplit('-', 1)[-1] for cid in table['case_ids'][key]) or '无'
            parts.append('<details><summary>'+label+'：'+str(c[key])+'例，展开病例编号</summary><p>'+cases+'</p></details>')
        parts.append('<details><summary>逐例查看待核查原因（'+str(table['unassigned'])+'例）</summary><table><tr><th>病例</th><th>正确性标签</th><th>该指标分数</th><th>具体原因（采样编号0–7）</th></tr>')
        for missing in table['unassigned_cases']:
            reasons = ['采样'+str(r['sample'])+'：'+r['reason'] for r in missing['missing_labels']]
            reasons.extend('采样'+str(r['sample'])+'：'+r['reason'] for r in missing['missing_scores'])
            parts.append('<tr><td>'+esc(missing['case_id'])+'</td><td>'+str(missing['correctness_labels'])+'/8</td><td>'+str(missing['confidence_scores'])+'/8</td><td>'+esc('；'.join(dict.fromkeys(reasons)))+'</td></tr>')
        parts.append('</table></details></article>')
    parts.append('</section>')
    return ''.join(parts)


def write_tables(target, summary, results, names):
    target = Path(target); tables = table_data(summary, results, names)
    save(target/'metric_quadrant_tables.json', {'summary_time': summary['time'], 'completed_cases': len(results), 'tables': tables})
    stream = io.StringIO(); writer = csv.writer(stream)
    writer.writerow(['metric', 'name', 'confidence_threshold', *KEYS, 'unassigned', 'completed_cases', 'label_only', 'score_only', 'both', *('independent_expected_'+k for k in KEYS), 'accuracy_threshold', 'split_rule'])
    for t in tables:
        writer.writerow([t['method'], t['name'], t['confidence_threshold'], *(t['counts'][k] for k in KEYS),
                         t['unassigned'], t['completed_cases'], *(t['unassigned_categories'][k] for k in ('label_only', 'score_only', 'both')),
                         *(t['independence_baseline']['expected_counts'][k] for k in KEYS), t['accuracy_threshold'], t['split_rule']])
    (target/'metric_quadrant_tables.csv').write_text('\ufeff'+stream.getvalue())
    block = render_tables(tables, summary.get('expected_cases', 50))
    start, end = '<!-- ALL_METRIC_TABLES_BEGIN -->', '<!-- ALL_METRIC_TABLES_END -->'
    report = target/'report.html'; document = report.read_text()
    if start in document:
        before, remainder = document.split(start, 1); _, after = remainder.split(end, 1)
        document = before+start+block+end+after
    else:
        marker = '<section><h2>四象限（按病例）</h2>'
        if marker not in document: raise ValueError('Cannot locate quadrant report section')
        document = document.replace(marker, start+block+end+marker, 1)
    tmp = report.with_name('report.html.tables.tmp'); tmp.write_text(document); tmp.replace(report)
    page = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>全部指标四象限计数表</title><style>body{max-width:1150px;margin:30px auto;font:15px/1.7 system-ui;padding:0 20px}table{border-collapse:collapse;width:100%;margin:12px 0}td,th{border:1px solid #dce2ea;padding:8px;text-align:left}th{background:#eef2f6}article{break-inside:avoid}details{margin:5px 0}code{color:#465b73}</style><h1>各指标四象限计数表</h1><p>统计时间：'+html.escape(summary['time'])+'；已完成 '+str(len(results))+'/50 病例。</p>'+block+'</html>'
    tmp = target/'metric_quadrant_tables.html.tmp'; tmp.write_text(page); tmp.replace(target/'metric_quadrant_tables.html')
    return tables
