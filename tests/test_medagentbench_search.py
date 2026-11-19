"""Offline protocol/metric tests: no model server and no real clinical write."""
import copy
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'search-depth'))
m=importlib.import_module('medagentbench_search')
core=importlib.import_module('block_search_v2')
from ama.web_medagentbench import FHIR

BASE='http://127.0.0.1:8080/fhir/'


def reference(value=3.8):
    return {'ok':True,'url':FHIR(BASE).url('Observation?patient=S123&code=K&_count=5000&_format=json'),
            'data':{'entry':[{'resource':{'effectiveDateTime':'2023-11-12T12:00:00+00:00',
                                         'valueQuantity':{'value':value}}}]}}


def evaluator(value=3.8):
    repo = Path(__file__).resolve().parents[1]
    source = Path(os.environ.get("AMA_MEDAGENTBENCH_SOURCE", repo / "local_data/medagentbench"))
    refsol = source / "refsol.py"
    if not refsol.is_file():
        pytest.skip("pinned MedAgentBench grader requires AMA_MEDAGENTBENCH_SOURCE")
    return m.OfficialEvaluator({'id':'task9_1','eval_MRN':'S123'}, refsol, BASE, reference(value))


def plan(value=3.8,decision='no_order',actions=None,evidence=None):
    data={'final_answer':[value],'decision':decision,'remaining_actions':actions or []}
    if evidence is not None:data['evidence_sufficiency']=evidence
    return data


def parse(data,**kwargs):
    return m.parse_plan({'content':json.dumps(data)},**kwargs)


def med_action(route='oral',dose=40):
    return {'method':'POST','url':BASE+'MedicationRequest','payload':{
        'resourceType':'MedicationRequest','medicationCodeableConcept':{'coding':[
            {'system':'http://hl7.org/fhir/sid/ndc','code':'40032-917-01','display':'Potassium'}]},
        'authoredOn':'2023-11-13T10:15:00+00:00','dosageInstruction':[{'route':route,
            'doseAndRate':[{'doseQuantity':{'value':dose,'unit':'mEq'}}]}],
        'status':'active','intent':'order','subject':{'reference':'Patient/S123'}}}


def lab_action():
    return {'method':'POST','url':BASE+'ServiceRequest','payload':{
        'resourceType':'ServiceRequest','code':{'coding':[{'system':'http://loinc.org','code':'2823-3'}]},
        'authoredOn':'2023-11-13T10:15:00+00:00','status':'active','intent':'order','priority':'stat',
        'subject':{'reference':'Patient/S123'},'occurrenceDateTime':'2023-11-14T08:00:00+00:00'}}


class Trace:
    def __init__(self):self.rows=[]
    def emit(self,kind,**kw):self.rows.append({'kind':kind,**copy.deepcopy(kw)})


class Provider:
    def __init__(self,responses):self.responses=iter(responses);self.trace=Trace();self.requests=[]
    def complete(self,history,tools=None,**kwargs):
        self.requests.append(copy.deepcopy(history));assert tools is None
        content=next(self.responses)
        return {'message':{'role':'assistant','content':content,'reasoning_content':'fixture reasoning'}}


def environment(responses, *, history=None, value=3.8):
    return m.BenchEnvironment(Provider(responses),FHIR(BASE),history or [{'role':'user','content':'Original task'}],
                              evaluator=evaluator(value))


def config(metric='answer_concentration',**changes):
    return core.SearchConfig(**dict(metric=metric,depth=1,candidates=2,eval_samples=2,
                                    branch_workers=1,eval_workers=1,max_steps=8,**changes))


def test_no_order_success_and_exact_final_value():
    e=evaluator()
    assert e.grade([{'role':'assistant','content':'FINISH([3.8])'}],'[3.8]')['success']
    assert not e.grade([{'role':'assistant','content':'FINISH([3.9])'}],'[3.9]')['success']
    assert not e.grade([{'role':'assistant','content':'FINISH(["3.8"])'}],'["3.8"]')['success']


def test_official_route_mismatch_is_preserved():
    f=FHIR(BASE)
    p=parse(plan(3.1,'order',[med_action(),lab_action()]))
    hist,answer=m.project_completion([],p,f)
    assert evaluator(3.1).grade(hist,answer)['success']
    p=parse(plan(3.1,'order',[med_action({'text':'oral'}),lab_action()]))
    hist,answer=m.project_completion([],p,f)
    assert not evaluator(3.1).grade(hist,answer)['success']


def test_round_budget_includes_hypothetical_posts_and_finish():
    p=parse(plan(3.1,'order',[med_action(),lab_action()]))
    history=[{'role':'assistant','content':'GET x'},{'role':'user','content':'feedback'}]*6
    projected,answer=m.project_completion(history,p,FHIR(BASE))
    assert evaluator(3.1).grade(projected,answer)['reason']=='round_limit'


def test_projection_does_not_write_fhir_or_mutate_history(monkeypatch):
    f=FHIR(BASE)
    monkeypatch.setattr(f,'get',lambda *_:pytest.fail('A scoring plan must not read FHIR'))
    history=[{'role':'user','content':'task'}];before=copy.deepcopy(history)
    p=parse(plan(3.1,'order',[med_action(),lab_action()]))
    projected,answer=m.project_completion(history,p,f)
    assert history==before and len(projected)==6
    assert json.loads(answer)==[3.1]
    assert m.accepted_posts(projected,f)==p.remaining_actions


def test_signature_distinguishes_numeric_value_patient_dose_and_order():
    f=FHIR(BASE);p=parse(plan(3.1,'order',[med_action(),lab_action()]))
    first=m.complete_plan_signature([],p,f)
    changed=copy.deepcopy(p);changed.final_answer=[3.2]
    assert m.complete_plan_signature([],changed,f)!=first
    changed=copy.deepcopy(p);changed.remaining_actions[0]['payload']['subject']['reference']='Patient/S124'
    assert m.complete_plan_signature([],changed,f)!=first
    changed=copy.deepcopy(p);changed.remaining_actions[0]['payload']['dosageInstruction'][0]['doseAndRate'][0]['doseQuantity']['value']=30
    assert m.complete_plan_signature([],changed,f)!=first
    changed=copy.deepcopy(p);changed.remaining_actions.reverse()
    assert m.complete_plan_signature([],changed,f)!=first


def test_descriptive_display_wording_does_not_change_signature():
    f=FHIR(BASE);p=parse(plan(3.1,'order',[med_action(),lab_action()]))
    q=copy.deepcopy(p)
    q.remaining_actions[0]['payload']['medicationCodeableConcept']['coding'][0]['display']='Potassium chloride tablets'
    assert m.complete_plan_signature([],p,f)==m.complete_plan_signature([],q,f)


@pytest.mark.parametrize('content',[None,'reasoning only','{"final_answer":[3.8],"decision":"no_order",',
    '{"final_answer":[],"final_answer":[3.8],"decision":"no_order","remaining_actions":[]}',
    '{"final_answer":[NaN],"decision":"no_order","remaining_actions":[]}'])
def test_incomplete_duplicate_or_nonfinite_plans_rejected(content):
    assert m.parse_plan({'content':content,'reasoning_content':'not used'}).error


def test_no_gets_or_tool_calls_in_probes():
    assert parse(plan(actions=[{'method':'GET','url':BASE+'Observation','payload':{}}])).error
    assert m.parse_plan({'content':json.dumps(plan()),'tool_calls':[{}]}).error


def test_terminal_probe_context_excludes_terminal_but_contains_current_feedback():
    env=environment([json.dumps(plan()),json.dumps(plan())])
    env.history.append({'role':'user','content':'Current GET result K=3.8'})
    before=copy.deepcopy(env.history)
    env.apply({'content':'FINISH([3.8])'},'end')
    result=m.PlanAssessment()(env,config(),'score')
    assert result['score']==1 and env.terminal
    assert env.history==before+[{'role':'assistant','content':'FINISH([3.8])'}]
    for request in env.provider.requests:
        assert request[:-1]==before and 'FINISH([3.8])' not in str(request[:-1])
        assert 'Current GET result K=3.8' in str(request)


def test_consistency_fixed_denominator_and_terminal_anchor():
    env=environment([json.dumps(plan()),'invalid'])
    result=m.PlanAssessment()(env,config(),'score')
    assert result['score']==.5 and result['invalid_samples']==1
    env=environment([json.dumps(plan(3.9)),json.dumps(plan(3.9))])
    env.apply({'content':'FINISH([3.8])'},'end')
    result=m.PlanAssessment()(env,config(),'score')
    assert result['score']==0 and result['terminal_anchor']


def test_evidence_mean_is_about_whole_plan_and_keeps_invalid_denominator():
    env=environment([json.dumps(plan(evidence=8)),'invalid'])
    result=m.PlanAssessment()(env,config('evidence_sufficiency'),'score')
    assert result['score']==4 and result['invalid_samples']==1


def test_oracle_scores_official_action_plan_and_never_leaks_reference_to_requests():
    low=plan(3.1,'order',[med_action(),lab_action()])
    env=environment([json.dumps(low),json.dumps(plan(3.1))],value=3.1)
    result=m.PlanAssessment()(env,config('oracle_similarity'),'score')
    assert result['score']==.5 and len(env.history)==1
    assert 'S123' not in str(env.provider.requests) # fixture actor prompt has no evaluator patient
    assert 'reference' not in str(env.provider.requests)


def test_terminal_oracle_uses_actual_answer_without_new_probes():
    env=environment([])
    env.apply({'content':'FINISH([3.9])'},'end')
    result=m.PlanAssessment()(env,config('oracle_similarity'),'score')
    assert result['score']==0 and not env.provider.requests
    assert result['requested_samples']==1


def test_fork_does_not_share_history_or_terminal_state():
    env=environment([]);child=env.fork('child')
    child.apply({'content':'FINISH([3.8])'},'end')
    assert not env.terminal and len(env.history)==1 and len(child.history)==2


def test_existing_search_can_commit_a_bench_terminal_with_custom_assessment():
    env=environment(['FINISH([3.8])','FINISH([3.9])'])
    def assess(e,c,label):
        return {'score':float(e.answer=='FINISH([3.8])'),'usable':True}
    result=core.search(env,config(),assess_fn=assess)
    assert result['stop']=='final_answer' and result['prediction']=='FINISH([3.8])'
    assert result['steps']==1
