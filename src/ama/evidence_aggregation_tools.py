"""Session provenance and HTTP calls only; evidence fusion runs on the server."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from .confidence_guidance import TOOL_CONFIDENCE_GUIDANCE
from .image_analysis_tools import SII_IMAGE_TOOL
from .tools import Tool, ToolResult
from .web import WebApp

NAME = 'EvidenceAggregator'
GUIDANCE = (
    "Use the image expert to build evidence for the clinical question. SII estimates the quality of each image description. "
    "Before your final diagnosis, organize the available results into alternative diagnostic hypotheses "
    "and consult the evidence fusion tool using the evidence IDs. "
    "Interpret its support, conflict and uncertainty alongside the original observations and missing "
    "evidence. The fusion output is advisory; decide yourself whether to investigate further or answer."
)


class EvidenceRegistry:
    def __init__(self):
        self.records = {}
        self.request_ids = {}
        self.lock = threading.RLock()

    def wrap(self, tool):
        original = tool.handler
        name = tool.name
        def analyze(query, image_ids):
            result = original(query=query, image_ids=image_ids)
            if result.metadata.get('status') == 'error':
                return result
            value = json.loads(result.text)
            request_id = value.get('request_id')
            if not isinstance(request_id, str) or not request_id:
                raise ValueError('Expert result lacks its authoritative request ID')
            record = {k:copy.deepcopy(value.get(k)) for k in
                      ('answer','analysis','confidence','image_ids','image_sha256','model','confidence_details',
                       'context_image_ids','context_image_sha256','image_context_sha256')}
            with self.lock:
                key=self.request_ids.setdefault(request_id,f'E{len(self.request_ids)+1}')
                first_query = self.records.get(key, {}).get("query", query.strip())
                record.update(evidence_id=key, source_request_id=request_id, expert=name, query=first_query)
                if key in self.records and self.records[key] != record:
                    raise ValueError('Evidence ID was reused with a different result')
                self.records[key] = record
            value['evidence_id'] = key
            metadata = {**result.metadata, 'aggregation_evidence_id':key}
            return ToolResult(json.dumps(value,ensure_ascii=False), images=result.images,
                              evidence_ids=result.evidence_ids, metadata=metadata)
        tool.handler = analyze
        tool.description += (' The returned evidence_id identifies this exact result for evidence fusion. '
                             'Retain it with the original answer and analysis.')
        return tool

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(list(self.records.values()))


def make_evidence_aggregator(registry, service_url, *, timeout=30):
    service_url = service_url.rstrip('/')
    def fuse(hypotheses, evidence_list):
        request = {'hypotheses':hypotheses, 'evidence_list':evidence_list,
                   'trusted_evidence':registry.snapshot()}
        data = json.dumps(request, ensure_ascii=False, allow_nan=False).encode()
        key = hashlib.sha256(data).hexdigest()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        for attempt in range(3):
            try:
                req = urllib.request.Request(service_url+'/v1/aggregate-evidence', data=data,
                    headers={'Content-Type':'application/json','Idempotency-Key':key})
                with opener.open(req,timeout=timeout) as response:
                    output=json.load(response)
                break
            except urllib.error.HTTPError as exc:
                detail=exc.read(4096).decode(errors='replace')
                if exc.code in {408,429,500,502,503,504} and attempt<2:
                    time.sleep(.5*(2**attempt));continue
                return ToolResult(json.dumps({'error':'aggregation_rejected','detail':detail,'retryable':exc.code>=500}),
                    metadata={'status':'error','request':request,'http_status':exc.code,'service_url':service_url})
            except (urllib.error.URLError,TimeoutError,OSError) as exc:
                if attempt<2:
                    time.sleep(.5*(2**attempt));continue
                return ToolResult(json.dumps({'error':'aggregation_unavailable','detail':str(exc),'retryable':True}),
                    metadata={'status':'error','request':request,'service_url':service_url})
        visible={k:output[k] for k in ('version','aggregation_id','status','recommendation',
            'score_semantics','posterior_belief','belief','plausibility','pignistic_probability',
            'uncertain_mass','conflict_score','hypothesis_labels','best_hypothesis','best_diagnosis','best_singleton_belief',
            'evidence_excluded','mapping_errors','mapping_warnings','unmapped_evidence_ids','argument_normalization','top_conflicting_pairs','warnings')}
        visible['evidence_used']=[{k:r[k] for k in ('evidence_id','image_ids','expert','confidence','supports','contradicts')}
                                  for r in output['evidence_used']]
        visible['distinct_image_groups']=len(output['source_groups'])
        return ToolResult(json.dumps(visible,ensure_ascii=False,allow_nan=False),
            metadata={'status':'completed','request':request,'response':output,'service_url':service_url})
    return Tool(NAME,
        description=(
            'Fuse already observed visual-expert results using dependency-aware Dempster–Shafer evidence theory. '
            'Declare 1–12 mutually exclusive alternative complete diagnoses as {id: "H1", diagnosis: "..."} objects, '
            'consolidating synonymous or overlapping labels. Map results by their short evidence_id (E1, E2, ...); '
            'the service automatically binds each ID to its original answer, analysis and stored score. '
            'supports lists hypothesis IDs (H1, H2, ...) to which this result assigns support, not co-occurring conditions; '
            'contradicts lists alternatives it explicitly rules out, not diagnoses merely absent from the text. '
            'Use __other__ for an unlisted alternative when needed. The service obtains confidence from the original '
            'result, pools repeated calls on the same image, and reports support, conflict and unresolved mass. '
            'No image is read and no medical finding is verified by this tool. Mapping confidence to evidence mass '
            'is experimental. Returned D-S support is not calibrated diagnostic probability. Status and recommendation '
            'are advisory; use original evidence and clinical context to decide your next action.'),
        parameters={'type':'object','properties':{
            'hypotheses':{'type':'array','items':{'type':'object','properties':{
                'id':{'type':'string','description':'H1, H2, etc.'},'diagnosis':{'type':'string'}},
                'required':['id','diagnosis'],'additionalProperties':False},'minItems':1,'maxItems':12,
                          'description':'Alternative complete diagnoses with short IDs.'},
            'evidence_list':{'type':'array','minItems':1,'maxItems':128,'items':{
                'type':'object','properties':{
                    'evidence_id':{'type':'string','description':'Exact evidence_id returned by a visual expert.'},
                    'supports':{'type':'array','items':{'type':'string'},'description':'Supported hypothesis IDs, e.g. ["H1"], or __other__.'},
                    'contradicts':{'type':'array','items':{'type':'string'},'description':'Explicitly excluded alternatives; optional.'},
                    'supporting_quote':{'type':'string','description':'Optional exact excerpt; original result is already bound by evidence_id.'},
                    'key_finding':{'type':'string','description':'Optional concise summary.'}},
                'required':['evidence_id','supports'],'additionalProperties':False}}},
            'required':['hypotheses','evidence_list'],'additionalProperties':False}, handler=fuse)


class EvidenceAggregationApp(WebApp):
    """Opt-in experiment profile; ordinary eight-tool UI remains unchanged."""
    def __init__(self,*args,aggregation_url=None,**kwargs):
        super().__init__(*args,**kwargs)
        settings=json.loads(self.config_path.read_text()).get('evidence_aggregation_service',{})
        self.aggregation_url=aggregation_url or settings.get('base_url') or os.environ.get('AMA_EVIDENCE_AGGREGATION_URL')
        if not self.aggregation_url:
            raise ValueError('An evidence aggregation service URL is required')

    def create_session(self,payload):
        initial=super().create_session(copy.deepcopy(payload))
        session=self.sessions[initial['id']]
        registry=EvidenceRegistry()
        for name,tool in session.agent.tools.items():
            if name == SII_IMAGE_TOOL:registry.wrap(tool)
        tool=make_evidence_aggregator(registry,self.aggregation_url)
        session.agent.tools[tool.name]=tool
        session.config['tools'].append(tool.name)
        for container in (session.config,session.agent.history[0]):
            field='system' if container is session.config else 'content'
            container[field]=container[field].replace(TOOL_CONFIDENCE_GUIDANCE,'').strip()+'\n\n'+GUIDANCE
        session.evidence_registry=registry
        source=Path(__file__)
        session.recorder.manifest['evidence_aggregation']={
            'service_url':self.aggregation_url,'binding_path':str(source),
            'binding_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'semantic_mapping':'Main Agent; short IDs bind full original text and score. Only verified optional quotations retained as source excerpts.',
            'confidence_source':'Session registry of original expert outputs; no LLM-generated scores'}
        session._save_manifest()
        session.recorder.history(session.agent,episode_id='session')
        return session.snapshot()
