"""Dataset observation IDs remain stable through tools and change with observations."""
import copy
import hashlib
import json
import re

import pytest
from ama import runner
from ama.tools import Tool,ToolResult

CLARIFICATION = "The runtime binds this response to the current dataset observation"

@pytest.mark.parametrize('ids,wrong_second',[(('t1','t2'),False),(('visit-A','visit-B'),False),(('t1','t2'),True)])
def test_dataset_turn_stays_stable_through_tools_and_accepts_next_observation(tmp_path,monkeypatch,ids,wrong_second):
    # Require the production prompt itself to contain the semantic rule.
    assert runner.DECISION_PROMPT.count(CLARIFICATION)==1
    root=tmp_path/'fixture';root.mkdir()
    (root/'dataset.json').write_text(json.dumps({'schema':'ama-dataset','name':'synthetic','splits':{'all':['synthetic']}}))
    (root/'instructions.txt').write_text('Use the released artificial report label as answer.label.')
    episode={'id':'synthetic','turns':[{'id':t,'observation':'Artificial observation; no patient data.',
      'evidence':[{'id':f'observation-{t}','text':'An artificial report can be retrieved.'}]} for t in ids]}
    (root/'episodes.jsonl').write_text(json.dumps(episode)+'\n')
    active={'id':None,'stage_one':set()}
    def first(observation):
        assert observation==active['id']
        active['stage_one'].add(observation)
        table=[{'index':i,'synthetic_value':i*7%97} for i in range(120)]
        return ToolResult(json.dumps({'key':hashlib.sha256(observation.encode()).hexdigest(),'rows':table}),
                          evidence_ids=[f'{observation}-stage-one'])
    def second(observation,key):
        assert observation==active['id'] and observation in active['stage_one']
        assert key==hashlib.sha256(observation.encode()).hexdigest()
        return ToolResult(json.dumps({'label':f'artificial-{observation}'}),evidence_ids=[f'{observation}-stage-two'])
    first_schema={'type':'object','properties':{'observation':{'type':'string'}},'required':['observation'],'additionalProperties':False}
    second_schema={'type':'object','properties':{'observation':{'type':'string'},'key':{'type':'string'}},'required':['observation','key'],'additionalProperties':False}
    tools=[Tool('first','Read artificial first-stage report.',first_schema,first),
           Tool('second','Read artificial second-stage report.',second_schema,second)]
    monkeypatch.setattr(runner,'load_tools',lambda *a,**kw:tools)
    class Model:
        name='offline-synthetic';config={'model':'offline-only'};timeout=1;last_usage=None
        def __init__(self):self.requests=[]
        def complete(self,history,tools=None):
            self.requests.append(copy.deepcopy(history))
            anchors=[p['text'] for m in history if m['role']=='user' and isinstance(m.get('content'),list)
                     for p in m['content'] if p.get('type')=='text' and p['text'].startswith('Turn: ')]
            assert anchors
            current=anchors[-1].removeprefix('Turn: ')
            active['id']=current
            index=(len(self.requests)-1)%3
            if index<2:
                arguments={'observation':current}
                if index==1:arguments['key']=hashlib.sha256(current.encode()).hexdigest()
                return {'role':'assistant','content':None,'tool_calls':[{'id':f'call-{len(self.requests)}',
                        'type':'function','function':{'name':'first' if index==0 else 'second','arguments':json.dumps(arguments)}}]}
            submitted=ids[0] if wrong_second and current==ids[1] else current
            result={'answer':{'label':f'artificial-{current}'},'citations':[f'{current}-stage-two'],
                    'reasoning_summary':'The released artificial report establishes this label.'}
            if wrong_second:result['turn_id']=submitted
            return {'role':'assistant','content':json.dumps(result)}
    model=Model();run=runner.execute(root,model,runs_root=tmp_path/'runs',max_calls=3)
    rows=[json.loads(l) for l in (run/'decisions.jsonl').read_text().splitlines()]
    assert len(model.requests)==6
    for index,history in enumerate(model.requests):
        assert CLARIFICATION in history[0]['content']
        messages=[m for m in history if m['role']=='user']
        assert len(messages)==1+index//3
        expected=ids[index//3]
        latest=[p['text'] for p in messages[-1]['content'] if p.get('type')=='text']
        assert f'Turn: {expected}' in latest
        assert not any(p.startswith('Final Decision turn_id:') for p in latest)
        assert sum(m['role']=='tool' for m in history)==index%3+(2 if index>=3 else 0)
    assert rows[0]['decision']['turn_id']==ids[0]
    assert [r['decision']['turn_id'] for r in rows]==list(ids)
    assert all(r['termination']=='completed' for r in rows)
    assert all(r['output_validation']['recovered_fields']=={} for r in rows)
    if wrong_second:
        assert rows[1]['output_validation']['supplied_legacy_turn_ids']==[ids[0]]
        assert not rows[1]['output_validation']['strict_compliance']
    else:
        assert all(r['output_validation']['strict_compliance'] for r in rows)
    events=[json.loads(l) for l in (run/'diagnostics.jsonl').read_text().splitlines()]
    assert [e['turn_id'] for e in events if e['kind']=='model_call']==[ids[0]]*3+[ids[1]]*3
    observation_releases=[e for e in events if e['kind']=='evidence_release' and e.get('source')=='observation']
    assert [e['turn_id'] for e in observation_releases]==list(ids)
    tool_releases=[e for e in events if e['kind']=='evidence_release' and e.get('source')=='tool']
    assert [e['turn_id'] for e in tool_releases]==[ids[0]]*2+[ids[1]]*2
    assert len({e['tool_call_id'] for e in tool_releases})==4
