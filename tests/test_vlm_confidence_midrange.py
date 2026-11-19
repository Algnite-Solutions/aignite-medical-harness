import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from vlm_confidence_midrange import normalization, normalize, midrange_quadrants


def case(cid, score, correct):
    return {'case_id': cid, 'rows': [{'sample': i, 'answer': 'dx', 'correct': int(i < correct), 'scores': {'m': score}} for i in range(8)]}


def test_user_example_uses_extremes_not_median():
    values = [2, 3, 4, 5, 5, 6, 9]
    scale = normalization(values)
    assert scale['raw_midpoint'] == 5.5
    assert normalize(5.5, scale) == .5
    assert [v for v in values if normalize(v, scale) > .5] == [6, 9]


def test_partial_measurements_use_actual_denominators():
    a, b, c = case('a', .9, 8), case('b', .1, 0), case('c', .5, 4)
    a['rows'][0]['correct'] = None
    b['rows'][0]['scores']['m'] = None
    r = midrange_quadrants([a, b, c], 'm')
    assert r['unassigned'] == 0
    assert r['cases'][0]['raw_accuracy'] == 1
    assert r['cases'][1]['raw_mean_confidence'] == pytest.approx(.1)
    assert r['cases'][2]['quadrant'] == 'low_confidence_low_accuracy'


def test_zero_valid_values_remain_unassigned():
    a, b = case('a', .9, 8), case('b', .1, 0)
    for row in a['rows']: row['correct'] = None
    for row in b['rows']: row['scores']['m'] = None
    assert midrange_quadrants([a, b], 'm')['unassigned'] == 2


def test_constant_axis_does_not_create_artificial_separation():
    r = midrange_quadrants([case('a', .8, 0), case('b', .8, 0)], 'm')
    assert r['confidence_normalization']['constant']
    assert r['accuracy_normalization']['constant']
    assert r['counts']['low_confidence_low_accuracy'] == 2
