import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import medthink_mcq_controls as mcq


def test_public_choice_prompt_is_identical_to_agent_construction():
    case = {'question': 'Public question', 'clinical_history': 'Public history',
        'is_longitudinal': True, 'timepoint_count': 2, 'interval_text': 'one month',
        'options': dict(zip('ABCDE', ['Dx one', 'Dx two', 'Dx three', 'Dx four', 'Dx five'])),
        'discussion': 'PRIVATE_DISCUSSION', 'correct_answer': 'B', 'title': 'PRIVATE_TITLE'}
    text = mcq.case_prompt(case)
    expected = ('Question:\nPublic question\n\nClinical history:\nPublic history'
        '\n\nLongitudinal case. Number of timepoints: 2; interval: one month\n\n'
        + mcq.ANSWER_CONTRACT + '\n\nAdditional instructions:\n' + mcq.options_text(case['options']))
    assert text == expected
    assert 'PRIVATE_' not in text and 'correct_answer' not in text
    for letter, value in case['options'].items():
        assert f'{letter}. {value}' in text


def test_choice_score_has_no_semantic_judge_or_partial_credit(tmp_path):
    result = {'failure': None, 'prediction': 'B', 'reference': 'C'}
    assert mcq.exact_score(tmp_path, result, {}, {})['score'] == 0
    other = tmp_path / 'other'; other.mkdir()
    assert mcq.exact_score(other, {**result, 'prediction': 'C'}, {}, {})['score'] == 1
    failed = tmp_path / 'truncated'; failed.mkdir()
    assert mcq.exact_score(failed, {**result, 'prediction': 'C', 'failure': 'truncated'}, {}, {})['score'] == 0


def test_control_and_treatment_keep_same_common_tool_contract():
    def session():
        return SimpleNamespace(agent=SimpleNamespace(tools={'ct_expert_with_confidence': SimpleNamespace(description='old')}),
            _save_manifest=lambda: None, recorder=SimpleNamespace(history=lambda *a, **k: None))
    a, b = session(), session()
    mcq.set_matched_descriptions(a, visible=False)
    mcq.set_matched_descriptions(b, visible=True)
    left = a.agent.tools['ct_expert_with_confidence'].description
    right = b.agent.tools['ct_expert_with_confidence'].description
    assert right.startswith(left)
    assert 'confidence' not in left
    assert 'answer options' in left and 'modality mismatch' in left.lower()
