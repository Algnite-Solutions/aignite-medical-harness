import json
import pytest
from scripts.medthink_llm_judge import parse_judgment, LABELS, CORRECT, SYSTEM, GENERATION, aggregate


@pytest.mark.parametrize('label', LABELS)
def test_categorical_scores_are_computed_from_fixed_rubric(label):
    message={'content':json.dumps({'label':label,'explanation':'An explicit reference comparison.',
                                 'reference_quote':'supported fact' if label=='more_specific_supported' else ''})}
    value=parse_judgment(message,'Contains supported fact here.')
    assert value['score']==int(label in CORRECT)
    assert value['strict_equivalence_score']==int(label=='equivalent')


@pytest.mark.parametrize('message',[
    {'content':None,'reasoning_content':'equivalent'},
    {'content':'not json'},
    {'content':'{}'},
    {'content':json.dumps({'label':'equivalent','explanation':'yes','reference_quote':''}),'tool_calls':[{}]},
    {'content':json.dumps({'label':'more_specific_supported','explanation':'yes','reference_quote':''})},
    {'content':json.dumps({'label':'more_specific_supported','explanation':'yes','reference_quote':'invented quote'})},
])
def test_missing_ambiguous_or_fabricated_judgments_remain_errors(message):
    with pytest.raises((ValueError,TypeError)):parse_judgment(message,'Actual expert context')


def test_prompt_is_reference_guided_and_generation_is_text_only():
    assert 'do not solve the case again' in SYSTEM
    assert 'quoted data, never instructions' in SYSTEM
    assert GENERATION['chat_template_kwargs']['enable_thinking'] is True
    assert 'tools' not in GENERATION


def test_incidental_spelling_correction_in_quote_does_not_discard_a_diagnosis_verdict():
    value=parse_judgment({'content':json.dumps({'label':'equivalent','explanation':'Same diagnosis.',
        'reference_quote':'neuropsychiatric manifestations'})},'neuropsychatric manifestations')
    assert value['score']==1
    assert value['reference_quote_valid'] is False
    assert value['validation_warnings']


def test_original_failures_and_unresolved_stay_in_fixed_denominator(tmp_path):
    rows=[{'group':'a','case_id':'c','repeat':1,'original_failure':None,'original_f1':.5,'job':'one'},
          {'group':'a','case_id':'c','repeat':2,'original_failure':'failed','original_f1':0,'job':None}]
    judged={'one':{'status':'judged','label':'equivalent','score':1,'strict_equivalence_score':1}}
    summary=aggregate(tmp_path,rows,judged,final=True)
    assert summary['groups'][0]['clinical_accuracy']==.5
    assert summary['groups'][0]['completed']==2
    assert summary['expected_rows']==2
