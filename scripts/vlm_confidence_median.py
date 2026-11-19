"""Median splits of normalized case confidence and accuracy; offline only."""
import copy
from datetime import datetime, timezone
import json
import re
import statistics

from vlm_confidence_midrange import midrange_quadrants, normalize, apply_midrange
from vlm_confidence_tables import save

VERSION = 'minmax_median_available_v1'


def median_quadrants(results, method, expected=8):
    q = midrange_quadrants(results, method, expected)
    for field, dimension in [('raw_mean_confidence', 'confidence_normalization'), ('raw_accuracy', 'accuracy_normalization')]:
        values = [r[field] for r in q['cases'] if r[field] is not None]
        scale = q[dimension]
        scale['raw_median'] = statistics.median(values) if values else None
        scale['raw_threshold'] = scale['raw_median']
        scale['normalized_threshold'] = normalize(scale['raw_median'], scale)
    q['rule_version'] = VERSION
    q['confidence_threshold'] = q['confidence_normalization']['normalized_threshold']
    q['accuracy_threshold'] = q['accuracy_normalization']['normalized_threshold']
    q['counts'] = dict.fromkeys(q['counts'], 0)
    for row in q['cases']:
        if row['mean_confidence'] is None or row['accuracy'] is None:
            row['quadrant'] = 'unassigned_no_valid_measurement_or_label'; continue
        high_c = row['raw_mean_confidence'] > q['confidence_normalization']['raw_median']
        high_a = row['raw_accuracy'] > q['accuracy_normalization']['raw_median']
        name = ('high' if high_c else 'low')+'_confidence_'+('high' if high_a else 'low')+'_accuracy'
        row['quadrant'] = name; q['counts'][name] += 1
    q['threshold_rule'] = 'Median of available case confidence means and median of available case accuracies, separately. Min-max normalization preserves the ordering; normalized medians need not equal 0.5.'
    q['ties'] = 'Strictly above the median is high; at or below is low. Identical values stay together; groups need not be equal-sized.'
    q['confidence_ties'] = sum(r['raw_mean_confidence'] == q['confidence_normalization']['raw_median'] for r in q['cases'] if r['raw_mean_confidence'] is not None)
    q['accuracy_ties'] = sum(r['raw_accuracy'] == q['accuracy_normalization']['raw_median'] for r in q['cases'] if r['raw_accuracy'] is not None)
    return q


def apply_median(target, summary, results, V):
    # Reuse the existing normalized display and update its data and split definitions.
    apply_midrange(target, copy.deepcopy(summary), results, V)
    summary['quadrants'] = {m: median_quadrants(results, m) for m in V.B.METHODS}
    summary['absolute_probability_quadrants'] = {}
    summary['quadrant_rule_version'] = VERSION
    summary['quadrant_updated_at'] = datetime.now(timezone.utc).isoformat()
    summary['quadrant_rule'] = 'Case confidence is the mean of valid scores; case accuracy is correct/valid labels. Min-max normalize both distributions. Split each axis at its own median, high strictly above, low at or below. Ties are not divided.'
    summary['missing_policy'] = 'Use available valid observations and retain actual denominators; only zero valid observations on an axis remain unassigned.'
    summary['normalization_scope'] = 'Quadrant plots and grouping only. Raw scores and answer-level AUROC, Brier and ECE are unchanged.'
    summary['interim_warning'] = 'Case medians may change until all 50 cases complete.'
    save(target/'summary.json', summary); save(target/'quadrants.json', summary['quadrants'])
    protocol = V.B.read(target/'protocol.json')
    protocol['quadrant_rule'] = {'version': VERSION, 'case_confidence': 'mean(valid scores)',
        'case_accuracy': 'correct / valid reference labels', 'normalization': 'Min-max separately over available case means and case accuracies',
        'cutoff': 'The median of each distribution, not the range midpoint and not a fixed normalized 0.5',
        'high': '>median', 'low': '<=median', 'ties': 'Identical values stay together in low; no forced 50/50 split',
        'partial_measurements': 'included with actual valid denominators', 'no_values': 'unassigned, not zero',
        'scope': 'Relative exploratory groups; not a clinical reliability cutoff'}
    save(target/'protocol.json', protocol)
    path = target/'report.html'; document = path.read_text()
    match = re.search(r'(<script id="data" type="application/json">)([\s\S]*?)(</script>)', document)
    if not match: raise ValueError('Report data block missing')
    packed = json.loads(match[2]); packed['summary'] = summary
    document = document[:match.start(2)]+json.dumps(packed, ensure_ascii=False).replace('<', '\\u003c')+document[match.end(2):]
    document = document.replace('Min–max归一化：0.5为原始区间中点', 'Min–max归一化：各轴按中位数划分')
    rule = "$('rule').textContent=`归一化置信中位数 ${f(q.confidence_threshold)}；归一化正确率中位数 ${f(q.accuracy_threshold)}；原始置信中位数 ${f(q.confidence_normalization.raw_median)}；原始正确率中位数 ${f(q.accuracy_normalization.raw_median)}。高>中位数，低≤中位数。同值不拆。已分组 ${q.cases.length-q.unassigned}，无有效值 ${q.unassigned}。`;"
    document, count = re.subn(r"\$\('rule'\)\.textContent=`[^`]*`;", lambda _: rule, document, count=1)
    if count != 1: raise ValueError('Threshold explanation missing')
    document = document.replace('横轴和纵轴均为Min–max归一化值，0.5对应各自原始分布的(最小值＋最大值)/2。病例均值与正确率按有效次数计算；只有完全没有有效值才单列。等于中点归低区间。相对高正确率不代表临床可靠。',
        '两轴均作Min–max归一化，并分别按各自分布中位数分界；归一化后的中位数不一定为0.5。高于中位数归高，等于或低于归低；同值不拆。病例均值和正确率按有效次数计算。相对高正确率不代表临床可靠。')
    document = document.replace('阶段性结果，观测极值与原始区间中点尚会变化。', '阶段性结果，各轴中位数尚会变化。')
    marker = "s+='<text x=\"400\""
    if marker not in document: raise ValueError('Chart axis marker missing')
    line = 'if(q.accuracy_threshold!=null)s+=`<line x1="70" y1="${Y(q.accuracy_threshold)}" x2="830" y2="${Y(q.accuracy_threshold)}" stroke="#586d85" stroke-dasharray="6"/>`;'
    document = document.replace(marker, line+'\n '+marker, 1)
    tmp = target/'report.html.median.tmp'; tmp.write_text(document); tmp.replace(path)
    return summary
