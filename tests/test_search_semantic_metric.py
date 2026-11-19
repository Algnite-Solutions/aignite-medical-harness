"""Semantic concentration contracts, independent of model or medical ground truth."""
import importlib
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'search-depth'))
from metrics_v2 import Sample, aggregate_samples
from semantic_metric_v2 import SemanticScorer


def score(answers,vectors,**kw):
    return aggregate_samples('semantic_concentration',answers,answer_vectors=vectors,**kw)


def test_soft_mode_counts_semantically_close_wordings_and_retains_literal_score():
    result=score([Sample('TB'),Sample('Tuberculosis')],{'tb':[1.,0.],'tuberculosis':[.9,math.sqrt(.19)]})
    assert result['answer_concentration']==.5
    assert result['score']==pytest.approx(.75)
    assert result['semantic_anchor']=='tb'
    assert result['samples'][1]['semantic_cosine']==pytest.approx(.9)
    assert result['samples'][1]['semantic_support']==pytest.approx(.5)


def test_distinct_answers_do_not_gain_support_below_the_floor():
    result=score([Sample('A')]*3+[Sample('B')],{'a':[1.,0.],'b':[.7,math.sqrt(.51)]})
    assert result['score']==.75


def test_invalid_probes_stay_in_fixed_denominator_and_duplicates_embed_once():
    observed=[]
    class Embeddings:
        def vectors(self,texts,*args):
            observed.extend(texts)
            return [[1.,0.] for _ in texts]
    result=SemanticScorer(Embeddings(),None).evaluate([Sample('TB'),Sample('tb!')]+[Sample(error='bad')]*6,'test')
    assert observed==['tb'] and result['score']==.25
    assert result['invalid_samples']==6 and result['requested_samples']==8


def test_all_invalid_is_unusable_and_does_not_call_embeddings():
    class Embeddings:
        def vectors(self,*args):pytest.fail('No answers to embed')
    result=SemanticScorer(Embeddings(),None).evaluate([Sample(error='bad')]*8,'test')
    assert result['score']==0 and not result['usable']


def test_no_transitive_clustering_bridge_merges_distant_answers():
    vectors={label:[math.cos(angle),math.sin(angle)] for label,angle in [('a',0),('b',.55),('c',1.1)]}
    result=score([Sample('A'),Sample('B'),Sample('C')],vectors)
    assert result['semantic_anchor']=='b' and result['score']<.6
    assert result['semantic_pairwise']['cosines'][0][2]<.8


@pytest.mark.parametrize('floor',[True,-.1,1,float('nan')])
def test_invalid_floor_is_rejected(floor):
    with pytest.raises(ValueError):score([Sample('A')],{'a':[1.]},similarity_floor=floor)


@pytest.mark.parametrize('vectors',[{}, {'a':[0.]}, {'a':[float('nan')]}, {'a':[True]}, {'a':[1.],'b':[1.,0.]}])
def test_missing_invalid_or_mismatched_vectors_never_get_a_confidence(vectors):
    with pytest.raises(ValueError):score([Sample('A'),Sample('B')],vectors)


def test_semantic_search_can_choose_diverse_wordings_over_a_literal_mode(monkeypatch):
    from tests.test_search_metrics_v2 import FakeEnvironment
    core=importlib.import_module('block_search_v2')
    import json
    def sample(env,index):
        answers=['A','A','B','B'] if env.branch!=1 else ['C','D','E','F']
        return {'content':json.dumps({'answer':answers[index]})}
    def evaluate(env,samples,label,floor):
        return score(samples,{'a':[1.,0.],'b':[0.,1.],**{x:[-1.,0.] for x in 'cdef'}},similarity_floor=floor)
    monkeypatch.setattr(FakeEnvironment,'score_semantic',evaluate,raising=False)
    result=core.search(FakeEnvironment(sample_fn=sample),core.SearchConfig(metric='semantic_concentration',depth=1,
        candidates=2,eval_samples=4,max_steps=1,branch_workers=1,eval_workers=1))
    cp=result['checkpoints'][0]
    assert cp['selected_score']==1 and cp['candidate_endpoints'][1]['evaluation']['answer_concentration']==.25
    assert '/root-001/' in cp['selected']


def test_embedding_error_is_unusable_instead_of_falling_back_to_literal(monkeypatch):
    from tests.test_search_metrics_v2 import FakeEnvironment
    core=importlib.import_module('block_search_v2')
    def broken(*args):raise ConnectionError('embedding offline')
    monkeypatch.setattr(FakeEnvironment,'score_semantic',broken,raising=False)
    result=core.search(FakeEnvironment(),core.SearchConfig(metric='semantic_concentration',depth=1,
        candidates=2,eval_samples=2,max_steps=1,branch_workers=1,eval_workers=1))
    assert result['stop']=='no_viable_branches'


def test_new_defaults_are_eight_candidates_and_eight_probes():
    core=importlib.import_module('block_search_v2');run=importlib.import_module('run_metrics_v2')
    assert core.SearchConfig().candidates==8 and core.SearchConfig().eval_samples==8
    args=run.parser().parse_args([])
    assert args.candidates==8 and args.eval_samples==8
    assert args.metrics==['answer_concentration','evidence_sufficiency','oracle_similarity']


def test_terminal_anchor_can_be_absent_from_samples_and_must_not_be_replaced_by_the_mode():
    result=score([Sample('A')]*8,{'a':[1.,0.],'actual b':[0.,1.]},anchor_answer='Actual B')
    assert result['score']==0 and result['usable']
    assert result['semantic_concentration']==1 and result['semantic_mode_answer']=='a'
    assert result['semantic_anchor']=='actual b' and result['terminal_answer']=='Actual B'
    assert result['metric_definition']=='terminal_answer_support_cosine_v1'
    assert result['semantic_score_mode']=='terminal_answer_support'
    assert all(s['semantic_support']==0 for s in result['samples'])


def test_terminal_anchor_uses_fixed_denominator_and_partial_semantic_support():
    result=score([Sample('A')]*6+[Sample('B'),Sample(error='invalid')],
                 {'a':[1.,0.],'b':[.9,math.sqrt(.19)]},anchor_answer='B')
    assert result['score']==pytest.approx((6*.5+1)/8)
    assert result['requested_samples']==8 and result['invalid_samples']==1


def test_terminal_scorer_embeds_actual_answer_but_not_gold_or_an_extra_llm_probe():
    observed=[]
    class Embeddings:
        def vectors(self,texts,*args):
            observed.extend(texts)
            return [[1.,0.] if x=='a' else [0.,1.] for x in texts]
    result=SemanticScorer(Embeddings(),None).evaluate([Sample('A')]*8,'terminal',anchor_answer='Actual B')
    assert observed==['a','actual b'] and result['score']==0


def test_all_invalid_terminal_samples_do_not_embed_or_become_a_valid_branch():
    class Embeddings:
        def vectors(self,*args):pytest.fail('No valid probe answers')
    result=SemanticScorer(Embeddings(),None).evaluate([Sample(error='bad')]*8,'terminal',anchor_answer='B')
    assert result['score']==0 and not result['usable'] and result['semantic_anchor']=='b'


def test_real_terminal_environment_uses_eight_independent_pre_answer_contexts(monkeypatch):
    import copy,json
    from types import SimpleNamespace
    run=importlib.import_module('run_metrics_v2');core=importlib.import_module('block_search_v2')
    monkeypatch.setattr(importlib.import_module('ama.tools'),'load_tools',lambda *args:[])
    observed=[];embedded=[];events=[]
    history=[{'role':'system','content':'Medical analysis.'},{'role':'user','content':'Case evidence.'},
             {'role':'assistant','content':None,'tool_calls':[{'id':'tool1','type':'function','function':{'name':'example','arguments':'{}'}}]},
             {'role':'tool','tool_call_id':'tool1','content':'Evidence obtained from tool.'}]
    def complete(messages,tools=None,**kwargs):
        observed.append((copy.deepcopy(messages),tools,kwargs))
        return {'message':{'role':'assistant','content':'{"answer":"Probe Y"}'}}
    class Embeddings:
        def vectors(self,texts,*args):
            embedded.extend(texts)
            return [[1.,0.] if text=='probe y' else [0.,1.] for text in texts]
    trace=SimpleNamespace(emit=lambda kind,**fields:events.append({'kind':kind,**fields}))
    env=run.Environment(SimpleNamespace(complete=complete,trace=trace),{},[],history,
                        semantic_scorer=SemanticScorer(Embeddings(),trace))
    env.apply({'role':'assistant','content':'Final diagnosis: SECRET_TERMINAL_X',
               'reasoning_content':'FINAL_REASONING_SECRET'},'terminal')
    branch=env.fork('terminal/fork')
    result=core.assess(branch,core.SearchConfig(metric='semantic_concentration',eval_samples=8),'terminal/evaluate')
    assert len(observed)==8 and len([e for e in events if e['kind']=='metric_sample'])==8
    for messages,tools,kwargs in observed:
        assert messages[:-1]==history and tools is None and kwargs['role']=='metric_probe'
        assert 'SECRET_TERMINAL_X' not in json.dumps(messages)
        assert 'FINAL_REASONING_SECRET' not in json.dumps(messages)
    assert embedded==['probe y','secret terminal x']
    assert result['score']==0 and result['terminal_answer']=='SECRET_TERMINAL_X'
    assert result['probe_context']=='before_terminal_answer'
    assert env.history==branch.history and env.answer=='SECRET_TERMINAL_X'


def test_mismatched_terminal_answer_loses_to_a_supported_continuing_path(monkeypatch):
    import json
    from tests.test_search_metrics_v2 import FakeEnvironment
    core=importlib.import_module('block_search_v2')
    def sample(env,index):
        return {'content':json.dumps({'answer':'A' if env.branch!=1 or index<4 else 'B'})}
    def evaluate(env,samples,label,floor):
        return score(samples,{'a':[1.,0.],'b':[0.,1.],'diagnosis 0':[-1.,0.]},
                     similarity_floor=floor,anchor_answer=env.answer if env.terminal else None)
    monkeypatch.setattr(FakeEnvironment,'score_semantic',evaluate,raising=False)
    result=core.search(FakeEnvironment(sample_fn=sample,terminal_roots=(0,)),
        core.SearchConfig(metric='semantic_concentration',depth=1,candidates=2,eval_samples=8,
                          max_steps=1,branch_workers=1,eval_workers=1))
    cp=result['checkpoints'][0]
    assert cp['candidate_endpoints'][0]['evaluation']['score']==0
    assert cp['candidate_endpoints'][0]['evaluation']['semantic_concentration']==1
    assert '/root-001/' in cp['selected'] and result['stop']=='max_steps'


def test_supported_terminal_candidate_stops_with_its_actual_answer(monkeypatch):
    import json
    from tests.test_search_metrics_v2 import FakeEnvironment
    core=importlib.import_module('block_search_v2')
    def evaluate(env,samples,label,floor):
        return score(samples,{'a':[1.,0.],'b':[0.,1.],'diagnosis 0':[1.,0.]},
                     similarity_floor=floor,anchor_answer=env.answer if env.terminal else None)
    def sample(env,index):
        return {'content':json.dumps({'answer':'A' if env.branch!=1 or index<4 else 'B'})}
    monkeypatch.setattr(FakeEnvironment,'score_semantic',evaluate,raising=False)
    result=core.search(FakeEnvironment(sample_fn=sample,terminal_roots=(0,)),
        core.SearchConfig(metric='semantic_concentration',depth=1,candidates=2,eval_samples=8,
                          max_steps=2,branch_workers=1,eval_workers=1))
    assert result['stop']=='final_answer' and result['prediction']=='diagnosis-0'
    assert result['steps']==1 and len(result['checkpoints'])==1


def test_current_step_retrieval_is_visible_to_both_state_and_terminal_probes(monkeypatch,tmp_path):
    import copy,json
    from types import SimpleNamespace
    run=importlib.import_module('run_metrics_v2');core=importlib.import_module('block_search_v2')
    returned=SimpleNamespace(images=[],text='CURRENT_STEP_RETRIEVED_EVIDENCE',metadata={},evidence_ids=['paper-1'])
    tool=SimpleNamespace(name='pubmed_search',on_images=None,definition=lambda:{'type':'function'},invoke=lambda args:returned)
    monkeypatch.setattr(importlib.import_module('ama.tools'),'load_tools',lambda *args:[tool])
    requests=[]
    def complete(history,tools=None,**kwargs):
        requests.append(copy.deepcopy(history))
        return {'message':{'content':'{"answer":"A"}'}}
    class Embeddings:
        def vectors(self,texts,*args):return [[1.,0.] for _ in texts]
    trace=SimpleNamespace(root=tmp_path,emit=lambda *args,**kwargs:None)
    env=run.Environment(SimpleNamespace(complete=complete,trace=trace),{},['pubmed_search'],
        [{'role':'user','content':'Case history'}],semantic_scorer=SemanticScorer(Embeddings(),trace))
    env.apply({'role':'assistant','content':None,'tool_calls':[{'id':'search-1','type':'function',
        'function':{'name':'pubmed_search','arguments':'{"query":"test"}'}}]},'step-001')
    config=core.SearchConfig(metric='semantic_concentration',eval_samples=8)
    state=core.assess(env,config,'state')
    env.apply({'role':'assistant','content':'Final diagnosis: TERMINAL_ANSWER_SECRET'},'step-002')
    terminal=core.assess(env,config,'terminal')
    assert len(requests)==16
    assert all('CURRENT_STEP_RETRIEVED_EVIDENCE' in json.dumps(history) and 'paper-1' in json.dumps(history) for history in requests)
    assert all('TERMINAL_ANSWER_SECRET' not in json.dumps(history) for history in requests)
    assert state['probe_context']=='current_history' and terminal['probe_context']=='before_terminal_answer'
