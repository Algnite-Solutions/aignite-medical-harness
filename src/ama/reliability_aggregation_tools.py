"""Opt-in development backend; harness supplies provenance, not fusion math."""
import json
import urllib.error
import urllib.request
import time
from .evidence_aggregation_tools import EvidenceAggregationApp,NAME
from .tools import Tool,ToolResult


def make_reliability_tool(session,url):
    def aggregate(hypotheses,evidence_ids):
        initial=json.loads((session.recorder.run_dir/'initial_request.json').read_text())['payload']
        texts=[]
        for message in initial['messages']:
            if message['role']!='user':continue
            content=message.get('content')
            if isinstance(content,str):texts.append(content)
            elif isinstance(content,list):texts.extend(part['text'] for part in content if part.get('type')=='text')
        request={'hypotheses':hypotheses,'evidence_ids':evidence_ids,
            'clinical_input':'\n\n'.join(texts),
            'trusted_evidence':session.evidence_registry.snapshot(),
            'available_image_ids':list(session.images)}
        body=json.dumps(request,ensure_ascii=False,allow_nan=False).encode()
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for attempt in range(3):
            try:
                req=urllib.request.Request(url.rstrip('/')+'/v1/aggregate-evidence',data=body,headers={'Content-Type':'application/json'})
                with opener.open(req,timeout=600) as response:result=json.load(response)
                break
            except urllib.error.HTTPError as exc:
                detail=exc.read(4096).decode(errors='replace')
                if attempt<2 and exc.code in {408,429,500,502,503,504}:
                    time.sleep(2**attempt);continue
                return ToolResult(json.dumps({'error':'aggregation_failed','detail':detail}),metadata={'status':'error','request':request,'service_url':url})
            except (OSError,TimeoutError) as exc:
                if attempt<2:time.sleep(2**attempt);continue
                return ToolResult(json.dumps({'error':'aggregation_unavailable','detail':str(exc)}),metadata={'status':'error','request':request,'service_url':url})
        # Full precision, all conditional distributions, and raw projections stay in the trace.
        visible={k:result[k] for k in ('version','status','aggregation_id','hypothesis_labels',
            'prior','posterior','ranking','margin','entropy','best_hypothesis','best_diagnosis',
            'image_coverage','missing_confidence_ids','score_semantics','recommendation','assumptions')}
        visible['source_effects']=result['source_effects']
        def compact(v):
            if isinstance(v,float):return round(v,5)
            if isinstance(v,dict):return {k:compact(x) for k,x in v.items()}
            if isinstance(v,list):return [compact(x) for x in v]
            return v
        return ToolResult(json.dumps(compact(visible),ensure_ascii=False,allow_nan=False),
            metadata={'status':'completed','request':request,'response':result,'service_url':url})
    return Tool(NAME,
        description=(
            'Assess alternative diagnoses using the original clinical input and observed visual-expert evidence. '
            'Provide short hypothesis IDs with diagnostic labels, plus the E1/E2 evidence IDs to consider. '
            'An unlisted-diagnosis alternative is added automatically. '
            'The service binds original text and scores automatically. It measures each observation’s effect '
            'on a closed-candidate diagnostic distribution relative to the clinical-input-only distribution, '
            'then adjusts that update using the original answer reliability. Repeated-image sources are pooled. '
            'You do not need to map supports/contradicts, copy scores or do arithmetic. '
            'Returned relative support is experimental, not calibrated diagnostic probability. '
            'The service may highlight an unlisted alternative or unrepresented images. '
            'Choose the next action yourself from the original evidence and assessment.'),
        parameters={'type':'object','properties':{
            'hypotheses':{'type':'array','minItems':1,'maxItems':12,'items':{'type':'object','properties':{
                'id':{'type':'string','description':'Unique short ID H1, H2, etc.'},'diagnosis':{'type':'string'}},
                'required':['id','diagnosis'],'additionalProperties':False}},
            'evidence_ids':{'type':'array','minItems':1,'maxItems':64,'items':{'type':'string'},
                'description':'Observed result IDs such as ["E1", "E2"].'}},
            'required':['hypotheses','evidence_ids'],'additionalProperties':False},handler=aggregate)


class ReliabilityAggregationApp(EvidenceAggregationApp):
    def create_session(self,payload):
        initial=super().create_session(payload);session=self.sessions[initial['id']]
        session.agent.tools[NAME]=make_reliability_tool(session,self.aggregation_url)
        session.recorder.manifest['evidence_aggregation']['algorithm']='reliability-gated prior-corrected likelihood updates; development version'
        session._save_manifest();session.recorder.history(session.agent,episode_id='session')
        return session.snapshot()
