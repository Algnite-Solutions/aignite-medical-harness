"""Matched direct-VLM and hidden-confidence controls for the frozen 500-case experiment."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
from dataclasses import asdict
import fcntl
import gzip
from io import BytesIO
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
from ama.confidence_guidance import TOOL_CONFIDENCE_GUIDANCE
from ama.image_catalog import format_image_catalog, safe_image_metadata
from ama.web_medthink import ANSWER_INSTRUCTION
from ama.tools import ToolResult

ARMS=('direct_vlm','agent_no_confidence')
ORIGINAL_MODEL=base.RecordedModel
ORIGINAL_WEBAPP=base.WebApp
DIRECT_SYSTEM=('You are a medical analysis assistant. Answer in English by default. '
    "Use the provided clinical information and original images to answer the user's question. "
    'Distinguish observations from hypotheses, explain key differentials, and state uncertainty. '
    'Never invent findings or sources.')


def case_prompt(case):
    text=f"Question:\n{case['question']}\n\nClinical history:\n{case['clinical_history']}"
    if case['is_longitudinal']:
        text+=f"\n\nLongitudinal case. Number of timepoints: {case['timepoint_count']}; interval: {case['interval_text']}"
    return text+'\n\n'+ANSWER_INSTRUCTION


def strip_tool_confidence(result):
    """Retain observational text; scoring output is available only in recorder metadata."""
    if result.metadata.get('status')=='error':
        return result
    payload=json.loads(result.text)
    visible={k:v for k,v in payload.items() if k in {
        'answer','analysis','image_ids','image_sha256','model','request_id','service_version',
        'prompt_version','usage','duration_ms','images','cached','truncated',
        'context_image_ids','context_image_sha256','image_context_sha256'}}
    detail=payload.get('confidence_details') or {}
    if detail:
        visible['image_applicability']={k:detail.get(k) for k in
            ['modality','detected_modality','modality_mismatch']}
    metadata=copy.deepcopy(result.metadata)
    metadata['confidence_ablation']={'hidden_from_agent':True,'original_tool_text':result.text}
    return ToolResult(json.dumps(visible,ensure_ascii=False),images=result.images,
                      evidence_ids=result.evidence_ids,metadata=metadata)


def wrap_handler(handler):
    def analyze(query, image_ids):
        return strip_tool_confidence(handler(query=query,image_ids=image_ids))
    return analyze


class NoConfidenceModel(ORIGINAL_MODEL):
    def complete(self,history,tools=None,*,tool_choice=None):
        # This exact catalog instruction is harness-generated, never clinical source text.
        for message in history:
            if message.get('role')!='user' or not isinstance(message.get('content'),list):continue
            for part in message['content']:
                if part.get('type')=='text':
                    part['text']=part['text'].replace('textual observations and confidence, with a focused query',
                                                     'textual observations, with a focused query')
        return super().complete(history,tools,tool_choice=tool_choice)


class NoConfidenceApp(ORIGINAL_WEBAPP):
    def create_session(self,payload):
        initial=super().create_session(payload)
        session=self.sessions[initial['id']]
        session.agent.history[0]['content']=session.agent.history[0]['content'].replace(TOOL_CONFIDENCE_GUIDANCE,'').strip()
        session.config['system']=session.config['system'].replace(TOOL_CONFIDENCE_GUIDANCE,'').strip()
        for name,tool in session.agent.tools.items():
            domain=name.removesuffix('_expert_with_confidence')
            tool.description=(f'Consult the {domain} visual expert. Pass exactly one released image ID '
                'and a focused question with any necessary clinical context. The remote expert reads '
                'the original image and returns its answer and analysis. Modality mismatch is advisory; '
                'the expert does not auto-route to another tool. Each call is independent; include '
                'context needed for this question. Identical requests reuse cached results.')
            tool.handler=wrap_handler(tool.handler)
        session._save_manifest()
        session.recorder.history(session.agent,episode_id='session')
        return session.snapshot()


def approximate_visual_tokens(width,height):
    # Model's Qwen image preprocessor: patch16, merge2, min65536/max16777216 pixels.
    factor=32;h=max(factor,round(height/factor)*factor);w=max(factor,round(width/factor)*factor)
    if h*w>16777216:
        ratio=math.sqrt(height*width/16777216);h=max(factor,math.floor(height/ratio/factor)*factor);w=max(factor,math.floor(width/ratio/factor)*factor)
    if h*w<65536:
        ratio=math.sqrt(65536/(height*width));h=math.ceil(height*ratio/factor)*factor;w=math.ceil(width*ratio/factor)*factor
    return h*w//1024


def prepare(parent,root,project,workers):
    parent,root,project=Path(parent).resolve(),Path(root).resolve(),Path(project).resolve()
    original=base.read(parent/'experiment.json')
    assert original['case_count']==500 and original['repeats']==1
    assert base.tree(parent/'snapshot')==original['snapshot_sha256']
    assert base.sha(parent/'cases.json')==original['cases_sha256']
    root.mkdir(parents=True,exist_ok=False)
    shutil.copytree(parent/'snapshot',root/'snapshot',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(__file__,root/'snapshot/scripts/medthink_expert_controls.py')
    shutil.copy2(parent/'cases.json',root/'cases.json')
    for arm in ARMS:
        folder=root/'arms'/arm;folder.mkdir(parents=True)
        for name in ['ama.json',*original['gateway_config_sha256']]:shutil.copy2(parent/name,folder/name)
    cases=base.read(root/'cases.json');source=base.BatchDataset(original['source_path'],500)
    assert source.fingerprint()==original['source_sha256']
    context=[]
    from PIL import Image
    for item in cases:
        key=item['case_id'];visual=0
        source_images={}
        for image in item['images']:
            raw,_,_=source.image(key,image['index']);source_images[image['index']]=base.hashlib.sha256(raw).hexdigest()
            assert source_images[image['index']]==image['sha256']
            with Image.open(BytesIO(raw)) as pic:visual+=approximate_visual_tokens(*pic.size)
        # A conservative text bound; exact processor preflight is required if it is close.
        text_bound=len((case_prompt(item['case'])+DIRECT_SYSTEM).encode())+250*len(item['images'])+512
        context.append({'case_id':key,'image_count':len(item['images']),'estimated_visual_tokens':visual,
                        'conservative_input_bound':visual+text_bound})
        reports=list((parent/'cases'/key/'records/medthink').glob('*/report.json'))
        assert len(reports)==1 and base.read(reports[0])['prompt']==case_prompt(item['case'])
    base.write_json(root/'direct_context_preflight.json',{'model_context':65536,'completion_budget':32768,
        'model_processor':{'patch_size':16,'merge_size':2,'min_pixels':65536,'max_pixels':16777216},
        'cases':context,'exact_text_tokenization_required':[r for r in context if r['conservative_input_bound']>32768]})
    if any(x['conservative_input_bound']>32768 for x in context):
        raise ValueError('Context bound needs exact processor audit before launching; originals were not resized or dropped')
    manifest={**original,'created_at':base.now(),'parent_experiment':str(parent),
        'parent_results_sha256':base.sha(parent/'results.json'),'arms':list(ARMS),'workers':workers,
        'expected_runs':1000,'repeats':1,'case_count':500,'occupancy_policy':'OFF while batch active; restore after terminal completion and actual GPU work idle',
        'direct_system':DIRECT_SYSTEM,'judge_max_tokens':32768,
        'judge_revision':'Same frozen judge prompt, schema, labels and sampling; budget 8192 -> 32768 to reduce observed judge truncations. Only failed parent judgments are retried separately; parent answers/results unchanged.',
        'ablations':{'direct_vlm':'All original images + identical clinical question/history/answer format; one completion; no tools or Agent loop.',
                     'agent_no_confidence':'Same eight named tools, answers/analysis and image IDs. Remove BERT score/provenance from model-visible tool JSON and remove score guidance. Full original result remains in trace metadata. Natural-language uncertainty in answer/analysis is preserved.'},
        'snapshot_sha256':base.tree(root/'snapshot'),'cases_sha256':base.sha(root/'cases.json'),
        'arm_config_sha256':{str(p.relative_to(root)):base.sha(p) for p in (root/'arms').glob('*/*.json')}}
    base.write_json(root/'experiment.json',manifest)
    base.write_json(root/'progress.json',{'status':'prepared','completed':0,'expected':1000,'active':{},'updated_at':base.now()})
    return manifest


def direct_case(root,item,dataset,manifest,judge):
    folder=root/'cases'/item['case_id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        assert base.sha(folder/'result.json')==(folder/'result.sha256').read_text().strip()
        return base.read(folder/'result.json')
    genfile=folder/'generation.json'
    if genfile.exists():result=base.read(genfile)
    else:
        metadata={f'image-{i+1}':safe_image_metadata(v) for i,v in enumerate(item['images'])}
        parts=[{'type':'text','text':case_prompt(item['case'])},
               {'type':'text','text':format_image_catalog(metadata,metadata)}];images=[]
        for i,v in enumerate(item['images']):
            raw,suffix,_=dataset.image(item['case_id'],v['index']);assert base.hashlib.sha256(raw).hexdigest()==v['sha256']
            parts.extend([{'type':'text','text':f'Original image: image-{i+1}'},
                          {'type':'image_url','image_url':{'url':f'data:image/{"png" if suffix==".png" else "jpeg"};base64,'+base64.b64encode(raw).decode()}}])
            images.append({'image_id':f'image-{i+1}','source_image_index':v['index'],'sha256':v['sha256'],**metadata[f'image-{i+1}']})
        config=base.read(root/manifest['config_filename'])['models']['qwen35']
        model=ORIGINAL_MODEL('qwen35',config,900,folder)
        history=[{'role':'system','content':manifest['direct_system']},{'role':'user','content':parts}]
        base.write_json(folder/'input.json',{'case_id':item['case_id'],'system':manifest['direct_system'],
            'user_text':case_prompt(item['case']),'images':images,'tools':None,'agent_loop':False})
        answer=None;error=None;failure=None;started=base.now()
        try:
            response_file=folder/'main-request-01/response.json'
            if response_file.exists():
                raw=base.read(response_file);choice=raw['choices'][0];reply=choice['message']
                model.last_usage=raw.get('usage');model.last_finish_reason=choice.get('finish_reason')
            elif (folder/'main-request-01').exists():
                raise RuntimeError('Interrupted request without saved response; preserved without redrawing the answer')
            else:
                reply=model.complete(history)
            if model.last_finish_reason in ['length','max_tokens']:failure='final_response_truncated'
            answer=reply.get('content')
            if reply.get('tool_calls') or not isinstance(answer,str) or not answer.strip():failure=failure or 'missing_final_content'
        except Exception as exc:failure='model_error';error=str(exc)
        finally:
            # Retain exact wire input losslessly without a second uncompressed base64 copy.
            request=folder/'main-request-01/request.json'
            if request.exists():
                with request.open('rb') as src,gzip.open(request.with_suffix('.json.gz'),'wb') as dst:shutil.copyfileobj(src,dst)
                request.unlink()
        extraction=base.recover_diagnosis(answer)
        if not extraction:failure=failure or 'missing_final_diagnosis'
        result={'case_id':item['case_id'],'case_number':item['case']['number'],'repeat':1,'started_at':started,'generated_at':base.now(),
                'answer':answer,'prediction':extraction.answer if extraction else None,'extraction':asdict(extraction) if extraction else None,
                'reference':item['reference']['correct_answer_text'],'failure':failure,'error':error,
                'status':'failed' if failure else 'completed','f1':base.token_f1(extraction.answer,item['reference']['correct_answer_text']) if extraction and not failure else 0.,
                'tool_call_count':0,'tool_usage':{},'tool_errors':0,'main_responses':1,
                'main_truncations':int(model.last_finish_reason in ['length','max_tokens']),'image_count':len(images)}
        base.write_json(genfile,result)
    result={**result,'gateway':manifest['endpoint'],'judge':base.judge_answer(folder,result,item,manifest,judge),'finished_at':base.now()}
    base.write_json(folder/'result.json',result);(folder/'result.sha256').write_text(base.sha(folder/'result.json')+'\n')
    return result


def summary(root,manifest,rows,active,status,repairs):
    groups={}
    for arm in ARMS:
        data=[r for r in rows if r['arm']==arm];n=len(data);correct=sum(r['judge']['score'] for r in data)
        groups[arm]={'completed':n,'expected':500,'correct':correct,'pass_at_1':correct/500 if n==500 else None,
            'completed_subset_pass_at_1':correct/n if n else None,'mean_f1':sum(r['f1'] for r in data)/n if n else None,
            'generation_failures':dict(Counter(r['failure'] for r in data if r.get('failure'))),
            'judge_status':dict(Counter(r['judge']['status'] for r in data)),
            'tool_errors':sum(r.get('tool_errors',0) for r in data),'main_truncations':sum(r.get('main_truncations',0) for r in data)}
    value={'updated_at':base.now(),'status':status,'completed':len(rows),'expected':1000,'active':active,
           'groups':groups,'parent_failed_judge_repairs':repairs,'parent_experiment':manifest['parent_experiment']}
    base.write_json(root/'summary.json',value);base.write_json(root/'progress.json',value)
    base.write_json(root/'results.json',sorted(rows,key=lambda r:(r['arm'],r['case_number'])))
    parent=base.read(Path(manifest['parent_experiment'])/'results.json');repaired=[]
    for r in parent:
        p=root/'parent_judge_repairs'/r['case_id']/'judgment.json'
        repaired.append({**r,'judge':base.read(p) if p.exists() else r['judge']})
    base.write_json(root/'parent_judge_repairs/summary.json',{'expected':repairs['expected'],'completed':repairs['completed'],
        'original_pass_at_1':sum(r['judge']['score'] for r in parent)/500,
        'rescored_pass_at_1':sum(r['judge']['score'] for r in repaired)/500,
        'judge_status':dict(Counter(r['judge']['status'] for r in repaired)),'original_results_untouched':True})
    return value


def run(root):
    root=Path(root).resolve();lock=(root/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=base.read(root/'experiment.json')
    assert base.tree(root/'snapshot')==manifest['snapshot_sha256'] and base.sha(root/'cases.json')==manifest['cases_sha256']
    assert all(base.sha(root/name)==digest for name,digest in manifest['arm_config_sha256'].items())
    assert base.sha(Path(manifest['parent_experiment'])/'results.json')==manifest['parent_results_sha256']
    dataset=base.BatchDataset(manifest['source_path'],500);assert dataset.fingerprint()==manifest['source_sha256']
    items=base.read(root/'cases.json');case_map={r['case_id']:r for r in items}
    judge=base.load_judge(root);judge.GENERATION={**judge.GENERATION,'max_tokens':manifest['judge_max_tokens']}
    base.WebApp=NoConfidenceApp;base.RecordedModel=NoConfidenceModel
    os.environ.setdefault('AISTUDIO_API_KEY','local');os.environ['AMA_IMAGE_SERVICE_URL']=manifest['endpoints'][0]
    os.environ['AMA_VISION_CONFIG']=str(root/'arms/agent_no_confidence/ama.json')
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    gateway_lock=threading.Lock();loads=[0]*len(manifest['endpoints']);cursor=0
    old=base.read(Path(manifest['parent_experiment'])/'results.json');failed={r['case_id']:r for r in old if r['judge']['status']=='judge_failed'}
    repairs={'expected':len(failed),'completed':0};jobs=[]
    # A few short judge repairs are mixed with the new generations, not used for answer selection.
    for i,item in enumerate(items):
        for arm in ARMS:jobs.append((arm,item))
        if item['case_id'] in failed:jobs.append(('parent_judge_repair',item))
    rows=[];active={};futures={}
    def worker(arm,item):
        nonlocal cursor
        folder=(root/'parent_judge_repairs'/item['case_id']) if arm=='parent_judge_repair' else root/'arms'/arm/'cases'/item['case_id']
        folder.mkdir(parents=True,exist_ok=True);assignment=folder/'gateway.json'
        with gateway_lock:
            index=base.read(assignment)['index'] if assignment.exists() else min(range(len(loads)),key=lambda i:(loads[i],(i-cursor)%len(loads)))
            cursor=(index+1)%len(loads);loads[index]+=1
            if not assignment.exists():base.write_json(assignment,{'index':index,'endpoint':manifest['endpoints'][index]})
        setting={**manifest,'endpoint':manifest['endpoints'][index],'config_filename':f'ama-{index}.json'}
        try:
            if arm=='parent_judge_repair':
                result=base.judge_answer(folder,failed[item['case_id']],item,setting,judge)
                return {'arm':arm,'case_id':item['case_id'],'judge':result}
            if arm=='agent_no_confidence':
                setting['agent_config']={**setting['agent_config'],'system':setting['agent_config']['system'].replace(TOOL_CONFIDENCE_GUIDANCE,'').strip()}
                result=base.run_case(root/'arms'/arm,item,dataset,setting,judge)
            else:result=direct_case(root/'arms'/arm,item,dataset,setting,judge)
            return {**result,'arm':arm}
        except Exception as exc:
            base.write_json(folder/'worker_error.json',{'error':repr(exc),'time':base.now()});raise
        finally:
            with gateway_lock:loads[index]-=1
    base.write_json(root/'process.json',{'pid':os.getpid(),'started_at':base.now(),'workers':manifest['workers']})
    print(json.dumps({'event':'started','time':base.now(),'expected':1000,'workers':manifest['workers']}),flush=True)
    with ThreadPoolExecutor(max_workers=manifest['workers']) as pool:
        pending=iter(jobs)
        def dispatch():
            if stop.is_set():return
            try:arm,item=next(pending)
            except StopIteration:return
            key=arm+'/'+item['case_id'];active[key]=base.now();futures[pool.submit(worker,arm,item)]=key
        for _ in range(manifest['workers']):dispatch()
        summary(root,manifest,rows,active,'running',repairs)
        try:
            while futures:
                done,_=wait(futures,timeout=10,return_when=FIRST_COMPLETED)
                for f in done:
                    active.pop(futures.pop(f));r=f.result()
                    if r['arm']=='parent_judge_repair':repairs['completed']+=1
                    else:rows.append(r)
                    print(json.dumps({'event':'job_completed','time':base.now(),'arm':r['arm'],'case_id':r['case_id'],
                                      'score':r['judge']['score'],'completed':len(rows),'repairs':repairs['completed']}),flush=True)
                    dispatch()
                summary(root,manifest,rows,active,'draining' if stop.is_set() else 'running',repairs)
        except BaseException:
            stop.set();summary(root,manifest,rows,active,'driver_failed',repairs);raise
    summary(root,manifest,rows,active,'completed' if len(rows)==1000 and repairs['completed']==repairs['expected'] else 'stopped',repairs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--parent',type=Path);p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--workers',type=int,default=64)
    a=p.parse_args()
    if a.action=='prepare':print(json.dumps(prepare(a.parent,a.out,a.project,a.workers)))
    else:run(a.out)
