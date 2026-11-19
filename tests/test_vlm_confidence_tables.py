import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from vlm_confidence_tables import table_data, render_tables, independence_baseline
from vlm_confidence_quadrants import quadrants


def case(cid, score, correct):
    return {'case_id': cid, 'rows': [{'sample': i, 'answer': 'dx', 'correct': int(i < correct), 'scores': {'m': score}} for i in range(8)]}


def test_disjoint_missing_reasons_and_complete_counts():
    a, b, c, d = case('a', .8, 8), case('b', .2, 0), case('c', .4, 0), case('d', .9, 0)
    b['rows'][0]['correct'] = None
    b['rows'][0]['reference_judge'] = {'status': 'measurement_failed', 'error': 'Generated response truncated'}
    c['rows'][0]['scores']['m'] = None
    d['rows'][0]['correct'] = None; d['rows'][0]['scores']['m'] = None
    results = [a, b, c, d]
    data = table_data({'quadrants': {'m': quadrants(results, 'm')}}, results, {'m': 'Example'})[0]
    assert data['unassigned'] == 3
    assert data['unassigned_categories'] == {'label_only': 1, 'score_only': 1, 'both': 1}
    assert data['assigned_cases']+data['unassigned'] == 4
    assert '裁判输出截断' in data['unassigned_cases'][0]['missing_labels'][0]['reason']


def test_each_metric_has_a_full_two_by_two_table():
    results = [case('a', .8, 8), case('b', .2, 0)]
    for result in results:
        for row in result['rows']: row['scores']['n'] = row['scores']['m']
    summary = {'quadrants': {m: quadrants(results, m) for m in ['m', 'n']}}
    data = table_data(summary, results, {'m': 'Metric M', 'n': 'Metric N'})
    document = render_tables(data)
    assert document.count('置信度＼正确率') == 2
    assert 'matrix-m' in document and 'matrix-n' in document
    assert all(t['counts']['high_confidence_high_accuracy'] == 1 for t in data)
    assert all(t['counts']['low_confidence_low_accuracy'] == 1 for t in data)


def test_random_independence_keeps_unbalanced_margins():
    counts = {'high_confidence_low_accuracy': 30, 'low_confidence_high_accuracy': 1,
              'high_confidence_high_accuracy': 2, 'low_confidence_low_accuracy': 17}
    baseline = independence_baseline(counts)
    assert baseline['assigned_cases'] == 50
    assert baseline['high_confidence_cases'] == 32
    assert baseline['low_accuracy_cases'] == 47
    assert baseline['expected_counts']['high_confidence_low_accuracy'] == 30.08
    assert baseline['expected_counts']['low_confidence_high_accuracy'] == 1.08
    assert baseline['expected_counts']['high_confidence_high_accuracy'] == 1.92
    assert baseline['expected_counts']['low_confidence_low_accuracy'] == 16.92


def test_uniform_expected_cells_require_balanced_margins():
    counts = {'high_confidence_low_accuracy': 20, 'low_confidence_high_accuracy': 20,
              'high_confidence_high_accuracy': 5, 'low_confidence_low_accuracy': 5}
    assert set(independence_baseline(counts)['expected_counts'].values()) == {12.5}
