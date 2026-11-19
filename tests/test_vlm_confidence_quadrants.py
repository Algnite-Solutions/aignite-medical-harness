import sys
from pathlib import Path
import hashlib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import vlm_confidence_quadrants as Q
import medthink_vlm_confidence as V


def case(name, confidence, correct):
    return {'case_id': name, 'rows': [{'correct': int(i < correct), 'scores': {'m': confidence}} for i in range(8)]}


def test_all_four_quadrants_and_four_of_eight_boundary():
    r = Q.quadrants([case('a', .9, 0), case('b', .1, 8), case('c', .8, 4), case('d', .2, 3)], 'm')
    assert r['confidence_threshold'] == .5
    assert set(r['counts'].values()) == {1}


def test_tied_confidence_is_not_forced_into_balanced_groups():
    r = Q.quadrants([case('a', 1., 0), case('b', 1., 8)], 'm')
    assert r['counts']['high_confidence_low_accuracy'] == 1
    assert r['counts']['high_confidence_high_accuracy'] == 1


def test_missing_label_or_measurement_is_not_medical_failure():
    a = case('a', .9, 8); a['rows'][0]['correct'] = None
    b = case('b', .2, 0); b['rows'][0]['scores']['m'] = None
    r = Q.quadrants([a, b], 'm')
    assert r['unassigned'] == 2
    assert sum(r['counts'].values()) == 0
    assert r['cases'][0]['observed_accuracy'] == 1
    assert r['cases'][0]['accuracy'] is None


def test_median_threshold_never_uses_gold():
    a = [case('a', .2, 0), case('b', .7, 8)]
    b = [case('a', .2, 8), case('b', .7, 0)]
    assert Q.quadrants(a, 'm')['confidence_threshold'] == Q.quadrants(b, 'm')['confidence_threshold']


def test_direct_context_attaches_all_original_images_without_gold(tmp_path):
    for name, data in [('a.png', b'first'), ('b.jpg', b'second')]: (tmp_path/name).write_bytes(data)
    row = {'case': {'question': 'QUESTION', 'clinical_history': 'HISTORY', 'is_longitudinal': False,
                    'imaging_findings': 'FORBIDDEN_FINDINGS'},
           'reference': {'correct_answer_text': 'FORBIDDEN_GOLD', 'discussion': 'FORBIDDEN_DISCUSSION'},
           'images': {str(i): {'path': name, 'sha256': hashlib.sha256((tmp_path/name).read_bytes()).hexdigest()}
                      for i, name in [(1, 'a.png'), (2, 'b.jpg')]}}
    context, images = V.build_context(tmp_path, row)
    assert [m['role'] for m in context] == ['system', 'user']
    assert len(images) == 2
    assert sum(p['type'] == 'image_url' for p in context[1]['content']) == 2
    assert all('FORBIDDEN' not in str(m) for m in context)
    (tmp_path/'a.png').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='SHA mismatch'): V.build_context(tmp_path, row)
