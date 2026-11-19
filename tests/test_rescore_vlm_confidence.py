import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from rescore_vlm_confidence import explicit_scores


def choice(content, finish='stop'):
    return {'message': {'content': content}, 'finish_reason': finish}


def test_explicit_scores_with_extra_fields_are_not_lost():
    d = explicit_scores(choice('{"probability_correct":0.9,"evidence_sufficiency":8,"diagnosis":"quoted label"}'))
    assert d['probability_correct'] == .9
    assert d['ignored_extra_fields'] == ['diagnosis']


def test_unique_nested_assessment_and_numeric_strings():
    d = explicit_scores(choice('{"evaluation":"text","json_output":{"probability_correct":"0.8","evidence_sufficiency":"7"}}'))
    assert d['probability_correct'] == .8
    assert d['source_json_path'] == '$.json_output'


@pytest.mark.parametrize('text', [
    '{"probability_correct":0.8}',
    '{"reasoning":"I am 90 percent confident"}',
    '{"probability_correct":true,"evidence_sufficiency":7}',
    '{"probability_correct":90,"evidence_sufficiency":7}',
    '{"probability_correct":0.9,"probability_correct":0.2,"evidence_sufficiency":7}',
    '{"a":{"probability_correct":0.9,"evidence_sufficiency":8},"b":{"probability_correct":0.2,"evidence_sufficiency":3}}',
    '{"alternative_diagnoses":{"probability_correct":0.9,"evidence_sufficiency":8}}',
])
def test_missing_ambiguous_or_other_diagnosis_values_are_not_invented(text):
    with pytest.raises(ValueError): explicit_scores(choice(text))


def test_truncated_response_is_not_salvaged_as_completed_measurement():
    with pytest.raises(ValueError, match='Truncated'):
        explicit_scores(choice('{"probability_correct":0.9,"evidence_sufficiency":8}', 'length'))
