import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from vlm_confidence_median import median_quadrants


def case(cid, score, correct=0):
    return {'case_id': cid, 'rows': [{'sample': i, 'answer': 'dx', 'correct': int(i < correct), 'scores': {'m': score}} for i in range(8)]}


def test_median_is_not_range_midpoint_or_fixed_normalized_half():
    values = [2, 3, 4, 5, 5, 6, 9]
    q = median_quadrants([case(str(i), value) for i, value in enumerate(values)], 'm')
    assert q['confidence_normalization']['raw_median'] == 5
    assert q['confidence_threshold'] == pytest.approx(3/7)
    assert sum('high_confidence' in row['quadrant'] for row in q['cases']) == 2


def test_zero_accuracy_ties_stay_low_without_random_partition():
    q = median_quadrants([case('a', .1), case('b', .2), case('c', .3), case('d', .4, 8)], 'm')
    assert q['accuracy_normalization']['raw_median'] == 0
    assert q['accuracy_threshold'] == 0
    assert q['accuracy_ties'] == 3
    assert sum('high_accuracy' in row['quadrant'] for row in q['cases']) == 1


def test_partial_observations_remain_valid_and_unobserved_remains_missing():
    a, b = case('a', .8, 8), case('b', .2, 0)
    a['rows'][0]['correct'] = None
    for row in b['rows']: row['scores']['m'] = None
    q = median_quadrants([a, b], 'm')
    assert q['cases'][0]['raw_accuracy'] == 1
    assert q['unassigned'] == 1
