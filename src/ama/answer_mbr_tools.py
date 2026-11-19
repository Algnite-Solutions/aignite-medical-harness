"""HTTP/provenance binding only; complete-answer reviews and MBR run remotely."""
import json
import time
import urllib.error
import urllib.request
from .evidence_aggregation_tools import EvidenceAggregationApp,NAME
from .tools import Tool,ToolResult

def make_answer_mbr_tool(session,url):
    def assess(evidence_ids):
        request={'session_id':session.id,'evidence_ids':evidence_ids,
            'trusted_evidence':session.evidence_registry.snapshot(),'available_image_ids':list(session.images)}
        body=json.dumps(request,ensure_ascii=False,allow_nan=False).encode()
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for attempt in range(3):
            try:
                req=urllib.request.Request(url.rstrip('/')+'/v1/aggregate-evidence',data=body,headers={'Content-Type':'application/json'})
                with op.open(req,timeout=900) as response:result=json.load(response)
                break
            except urllib.error.HTTPError as exc:
                detail=exc.read(8192).decode(errors='replace')
                if attempt<2 and exc.code in (408,429,500,502,503,504):time.sleep(2**attempt);continue
                return ToolResult(json.dumps({'error':'diagnostic_review_failed','detail':detail}),metadata={'status':'error','request':request,'service_url':url})
            except (OSError,TimeoutError) as exc:
                if attempt<2:time.sleep(2**attempt);continue
                return ToolResult(json.dumps({'error':'diagnostic_review_unavailable','detail':str(exc)}),metadata={'status':'error','request':request,'service_url':url})
        visible={k:result[k] for k in ('version','status','aggregation_id','selected','selected_id','ranking','minimum_empirical_risk',
            'selection_mode','valid_reviews','distinct_diagnostic_groups','missing_confidence_ids','score_semantics','assumptions',
            'review_budget','cached','recommendation','warnings') if k in result}
        visible['diagnostic_checks']=[{k:r[k] for k in ('id','status','expert','primary_image_id','answer','confidence','error') if k in r}
            |({'analysis':r['analysis'][:1800]} if r.get('analysis') else {}) for r in result['reviews']]
        return ToolResult(json.dumps(visible,ensure_ascii=False,allow_nan=False),
            metadata={'status':'completed','request':request,'response':result,'service_url':url})
    return Tool(NAME,
        description=(
            'Obtain and compare four independent complete-case diagnostic checks from the already consulted '
            'visual-expert profiles. Provide observed evidence IDs such as ["E1", "E2"]. '
            'The service reuses the same original clinical input and case images already available to those experts, '
            'without feeding their previous conclusions to the new checks. Each new check returns a complete '
            'diagnostic answer and its own frozen-BERT confidence. These confidences target those complete answers, '
            'rather than the accuracy of earlier local observations. The service groups equivalent diagnoses and '
            'minimizes confidence-weighted semantic disagreement (MBR). This is experimental relative support, '
            'not a calibrated disease posterior; all checks share a model and images. '
            'Four checks are cached per trajectory and original case context; repeat calls reuse them. '
            'Compare their reasoning, disagreements and applicability with the observed evidence and decide '
            'yourself whether to inspect further or give a final diagnosis.'),
        parameters={'type':'object','properties':{'evidence_ids':{'type':'array','minItems':1,'maxItems':64,
            'items':{'type':'string'},'description':'Already observed visual-result IDs, e.g. ["E1", "E2"].'}},
            'required':['evidence_ids'],'additionalProperties':False},handler=assess)

class AnswerConfidenceMBRApp(EvidenceAggregationApp):
    def create_session(self,payload):
        initial=super().create_session(payload);session=self.sessions[initial['id']]
        session.agent.tools[NAME]=make_answer_mbr_tool(session,self.aggregation_url)
        session.recorder.manifest['evidence_aggregation']['algorithm']='Four complete diagnostic checks with answer-specific frozen-BERT scores; confidence-weighted semantic MBR; bounded/cache-reused per trajectory/context.'
        session._save_manifest();session.recorder.history(session.agent,episode_id='session')
        return session.snapshot()
