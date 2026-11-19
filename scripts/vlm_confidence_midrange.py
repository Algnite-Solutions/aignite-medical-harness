"""Min-max normalized case quadrants split at the range midpoint, offline only."""
import math
import re

from vlm_confidence_tables import save

VERSION = 'minmax_midrange_available_v1'
KEYS = ('high_confidence_low_accuracy', 'low_confidence_high_accuracy',
        'high_confidence_high_accuracy', 'low_confidence_low_accuracy')


def normalization(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return {'min': None, 'max': None, 'raw_midpoint': None, 'constant': False, 'normalized_threshold': .5}
    low, high = min(valid), max(valid)
    return {'min': low, 'max': high, 'raw_midpoint': (low+high)/2,
            'constant': low == high, 'normalized_threshold': .5}


def normalize(value, scale):
    if value is None: return None
    if scale['constant']: return .5
    if value == scale['raw_midpoint']: return .5
    return (value-scale['min'])/(scale['max']-scale['min'])


def midrange_quadrants(results, method, expected=8):
    rows = []
    for result in results:
        labels = [a['correct'] for a in result['rows'] if type(a.get('correct')) is int and a['correct'] in (0, 1)]
        scores = [a.get('scores', {}).get(method) for a in result['rows']]
        scores = [float(v) for v in scores if type(v) in (int, float) and math.isfinite(v)]
        rows.append({'case_id': result['case_id'], 'correct': sum(labels), 'labeled': len(labels), 'expected': expected,
                     'confidence_samples': len(scores), 'raw_accuracy': sum(labels)/len(labels) if labels else None,
                     'raw_mean_confidence': sum(scores)/len(scores) if scores else None})
    confidence_scale = normalization([r['raw_mean_confidence'] for r in rows])
    accuracy_scale = normalization([r['raw_accuracy'] for r in rows])
    counts = dict.fromkeys(KEYS, 0)
    for row in rows:
        row['mean_confidence'] = normalize(row['raw_mean_confidence'], confidence_scale)
        row['accuracy'] = normalize(row['raw_accuracy'], accuracy_scale)
        row['observed_accuracy'] = row['raw_accuracy']
        row['mean_available_confidence'] = row['raw_mean_confidence']
        row['partial_inputs'] = row['labeled'] < expected or row['confidence_samples'] < expected
        if row['mean_confidence'] is None or row['accuracy'] is None:
            row['quadrant'] = 'unassigned_no_valid_measurement_or_label'; continue
        high_c = row['raw_mean_confidence'] > confidence_scale['raw_midpoint']
        high_a = row['raw_accuracy'] > accuracy_scale['raw_midpoint']
        key = ('high' if high_c else 'low')+'_confidence_'+('high' if high_a else 'low')+'_accuracy'
        row['quadrant'] = key; counts[key] += 1
    return {'method': method, 'rule_version': VERSION, 'confidence_threshold': .5, 'accuracy_threshold': .5,
            'confidence_normalization': confidence_scale, 'accuracy_normalization': accuracy_scale,
            'threshold_rule': 'Range midpoint (min+max)/2, equivalent to 0.5 after min-max normalization; not the median.',
            'ties': 'Strictly above midpoint is high; at or below is low. Equal values are not split.',
            'constant_distribution': 'Map all equal values to 0.5, mark no discrimination, and keep ties in low.',
            'missing_policy': 'Mean score over valid measurements and accuracy over valid labels; retain denominators. Only zero valid scores/labels are unassigned.',
            'counts': counts, 'unassigned': sum(r['quadrant'].startswith('unassigned') for r in rows),
            'partial_assigned': sum(r['partial_inputs'] and not r['quadrant'].startswith('unassigned') for r in rows),
            'cases': rows}


def apply_midrange(target, summary, results, V):
    summary['quadrants'] = {m: midrange_quadrants(results, m) for m in V.B.METHODS}
    summary['absolute_probability_quadrants'] = {}
    summary['quadrant_rule_version'] = VERSION
    summary['quadrant_rule'] = 'Each case: mean of valid confidence scores and correct/valid labels. Normalize each case distribution to [0,1] using observed min/max. Both axes: high >0.5, low <=0.5, equivalent to raw (min+max)/2. Not a median split.'
    summary['missing_policy'] = 'Partial valid measurements are included with actual denominators; no missing scores/labels are imputed. Cases with zero valid values on either axis remain unassigned.'
    summary['normalization_scope'] = 'Quadrant visualization only; answer-level AUROC, Brier, ECE and raw scores remain unchanged.'
    summary['interim_warning'] = 'Observed min/max and range midpoints may change until all 50 cases complete.'
    save(target/'summary.json', summary); save(target/'quadrants.json', summary['quadrants'])
    protocol = V.B.read(target/'protocol.json')
    protocol['quadrant_rule'] = {'version': VERSION, 'case_confidence': 'mean(valid scores)',
        'case_accuracy': 'correct / valid reference labels', 'normalization': '(x-min)/(max-min) over case values, separately for each metric and accuracy',
        'cutoff': '0.5 normalized, equivalent to (min+max)/2 raw; not median',
        'high': '>0.5', 'low': '<=0.5', 'partial_measurements': 'included with explicit actual denominators',
        'no_values': 'unassigned, not filled with zero', 'constant_distribution': 'normalized 0.5, low tie, marked no discrimination',
        'scope': 'Exploratory relative intervals, not calibrated medical certainty or a clinical accuracy threshold'}
    save(target/'protocol.json', protocol)
    # Re-render data, then replace legacy complete-case/median-only presentation.
    V.render_report(target, summary, results)
    path = target/'report.html'; document = path.read_text()
    document, count = re.subn(r'<select id="mode">.*?</select>',
        '<select id="mode"><option value="relative">Min–max归一化：0.5为原始区间中点</option></select>', document, count=1)
    if count != 1: raise ValueError('Cannot locate display mode selector')
    rule = "$('rule').textContent=`归一化分界均为0.5；原始置信度中点 ${f(q.confidence_normalization.raw_midpoint)}；原始正确率中点 ${f(q.accuracy_normalization.raw_midpoint)}。高区间>中点，低区间≤中点。已分组 ${q.cases.length-q.unassigned}，无有效值 ${q.unassigned}。`;"
    document, count = re.subn(r"\$\('rule'\)\.textContent=`[^`]*`;", lambda _: rule, document, count=1)
    if count != 1: raise ValueError('Cannot locate display threshold explanation')
    document = document.replace('横轴：病例平均置信度/分数；纵轴：8次诊断正确率。阈值相等归高组。点击散点或病例编号查看8次答案。未满8份有效评分或正确性标签的病例单列，不填0。分数中位数只表示相对高低，并不等于正确概率。',
        '横轴和纵轴均为Min–max归一化值，0.5对应各自原始分布的(最小值＋最大值)/2。病例均值与正确率按有效次数计算；只有完全没有有效值才单列。等于中点归低区间。相对高正确率不代表临床可靠。')
    document = document.replace('病例平均置信度 / 指标分数', '病例置信分数（Min–max归一化）')
    document = document.replace('>诊断正确率</text>', '>正确率（归一化）</text>')
    document = document.replace('<th>平均分数</th><th>正确/8</th>', '<th>归一化置信分数</th><th>正确/有效次数</th>')
    document = document.replace('<th>当前指标</th>', '<th>单次原始指标</th>')
    document = document.replace("${f(r.mean_confidence)}, accuracy=${f(r.accuracy)}", "${f(r.mean_confidence)}, normalized_accuracy=${f(r.accuracy)}, raw_accuracy=${f(r.raw_accuracy)}")
    document = document.replace('阶段性结果，分界线尚会变化。', '阶段性结果，观测极值与原始区间中点尚会变化。')
    def rename_chart_labels(match):
        text = match[0]
        for old, new in [('高置信·低正确率', '相对高置信·相对低正确率'), ('低置信·高正确率', '相对低置信·相对高正确率'),
                         ('高置信·高正确率', '相对高置信·相对高正确率'), ('低置信·低正确率', '相对低置信·相对低正确率')]:
            text = text.replace(old, new)
        return text
    document = re.sub(r'const names=\{[^\n]*\};', rename_chart_labels, document, count=1)
    tmp = target/'report.html.midrange.tmp'; tmp.write_text(document); tmp.replace(path)
    return summary
