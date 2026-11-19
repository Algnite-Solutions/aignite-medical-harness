import importlib.util
import math
from pathlib import Path

from ama.diagnosis_extraction import recover_diagnosis

spec = importlib.util.spec_from_file_location('repair_confidence', Path(__file__).parents[1]/'scripts/repair_vlm_confidence.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_recovered_tokens_use_existing_probabilities_and_exclude_markup():
    text='The most likely diagnosis is **Sarcoma**.'
    words=['The most likely diagnosis is ', '**', 'Sarcoma', '**', '.']
    rows=[{'token':word,'logprob':math.log(.8 if word=='Sarcoma' else .01),
           'top_logprobs':[{'token':word,'logprob':math.log(.8)}]} for word in words]
    raw={'choices':[{'logprobs':{'content':rows}}]}
    score=module.token_scores(raw,text,recover_diagnosis(text))
    assert score['available']
    assert score['answer_token_count']==1
    assert abs(score['token_geomean']-.8)<1e-12
    assert abs(score['token_min']-.8)<1e-12


def test_unaligned_saved_tokens_are_missing_not_a_new_model_request():
    text='The most likely diagnosis is **Sarcoma**.'
    raw={'choices':[{'logprobs':{'content':[]}}]}
    assert module.token_scores(raw,text,recover_diagnosis(text))['available'] is False
