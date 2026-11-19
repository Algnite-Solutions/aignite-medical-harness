import importlib.util
import math
from pathlib import Path
import pytest

path=Path(__file__).resolve().parents[1]/'scripts/confidence_metrics.py'
spec=importlib.util.spec_from_file_location('confidence_metrics_under_test',path)
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)


def test_semantic_consensus_and_leave_one_out():
    d=C.distribution_scores(['same']*8,[list(range(8))])
    assert d['semantic_entropy_nats']==0
    assert d['semantic_support_loo']==[1]*8
    d=C.distribution_scores([str(i)for i in range(8)],[[i]for i in range(8)])
    assert d['semantic_entropy_nats']==pytest.approx(math.log(8))
    assert d['semantic_support_loo']==[0]*8
    assert d['semantic_entropy_confidence']==pytest.approx(1/8)


def test_missing_samples_do_not_improve_confidence_by_shrinking_denominator():
    d=C.distribution_scores(['x']*7+[None],[list(range(7)),[7]])
    assert d['semantic_support_loo'][0]==pytest.approx(6/7)
    assert d['semantic_support_loo'][7]is None
    assert d['semantic_modal_mass']==7/8


def test_invalid_partition_rejected():
    with pytest.raises(ValueError):C.validate_clusters([[0,1],[1,2]],3)
    with pytest.raises(ValueError):C.validate_clusters([[False]],1)


def test_binary_missing_label_is_unavailable_not_zero():
    choice={'logprobs':{'content':[{'top_logprobs':[{'token':'A','logprob':-.01}]}]}}
    assert not C.binary_probability(choice,'A')['available']
    choice['logprobs']['content'][0]['top_logprobs'].append({'token':'B','logprob':-2.})
    assert C.binary_probability(choice,'A')['probability']==pytest.approx(math.exp(-.01)/(math.exp(-.01)+math.exp(-2.)))


def test_token_confidence_excludes_reasoning_and_protocol_tokens():
    rows=[{'token':'thoughts Final diagnosis: wrong\nFinal diagnosis:', 'logprob':-20.},
          {'token':' TARGET','logprob':-.2,'top_logprobs':[{'token':' TARGET','logprob':-.2}]},
          {'token':'<|im_end|>','logprob':-40.}]
    d=C.diagnosis_token_scores({'logprobs':{'content':rows}},'TARGET')
    assert d['available']
    assert d['answer_token_count']==1
    assert d['token_geomean']==pytest.approx(math.exp(-.2))
    assert not C.diagnosis_token_scores({'logprobs':{'content':rows}},'OTHER')['available']


def test_auroc_ties_and_selective_prediction_ties():
    assert C.auc([0,1],[.5,.5])==.5
    assert C.auc([0,1],[.2,.8])==1
    assert C.auc([1,1],[.2,.8])is None
    rows=[{'case_id':str(i),'correct':y,'scores':{'c':.5}}for i,y in enumerate([1,0,0,1])]
    d=C.evaluate(rows,'c',calibration=True)
    assert d['aurc']==.5
    assert d['brier']==.25
    assert d['accuracy_at_coverage']['0.25']==.5


def test_embedding_support_has_no_own_vote():
    answers=['x']*8
    vectors=[[1.,0.]]*7+[[0.,1.]]
    d=C.embedding_scores(answers,vectors)
    assert d['embedding_support_loo'][0]==pytest.approx(6/7)
    assert d['embedding_support_loo'][7]==0
