#!/usr/bin/env python3
"""Isolated direct-image MedThink baseline: one completion per case, no Agent/tools."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.util
import json
import mimetypes
import os
from pathlib import Path
import shutil
import signal
import threading
import time
import urllib.error
import urllib.request

SYSTEM = ('You are a medical image analysis assistant. Answer in English by default. '
          'Use the supplied clinical history and images to answer the question. '
          'Distinguish observations from hypotheses, explain key differentials, and state uncertainty. '
          'Never invent findings.')
ANSWER_INSTRUCTION = 'Provide a short answer in English, without option letters. End with a separate line: Final diagnosis: <your diagnosis or insufficient evidence>.'


def now(): return datetime.now(timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def encoded(data): return (json.dumps(data, ensure_ascii=False, indent=2) + '\n').encode()


def write(path, data):
    path=Path(path);tmp=path.with_name(path.name+'.tmp');tmp.write_bytes(encoded(data));os.replace(tmp,path)


def event(path, kind, **fields):
    with path.open('a') as f:f.write(json.dumps({'time':now(),'kind':kind,**fields},ensure_ascii=False)+'\n')


def prompt(case):
    text=f"Question:\n{case['question']}\n\nClinical history:\n{case['clinical_history']}"
    if case['is_longitudinal']:
        text+=f"\n\nLongitudinal case. Number of timepoints: {case['timepoint_count']}; interval: {case['interval_text']}"
    return text+'\n\n'+ANSWER_INSTRUCTION


def prepare(parent, out):
    parent,out=Path(parent).resolve(),Path(out).resolve()
    if out.exists():raise ValueError('Use a new directory to prepare a baseline.')
    original=read(parent/'experiment.json')
    assert original['case_count']==50 and original['repeats']==8
    for relative,digest in original['input_sha256'].items():
        if sha(parent/'inputs'/relative)!=digest:raise ValueError(f'Changed frozen parent input: {relative}')
    scoring=Path((parent/'rescoring/latest.txt').read_text().strip())
    original_scoring=read(scoring/'manifest.json')
    assert sha(scoring/'frozen_scoring.py')==original_scoring['frozen_files_sha256']['frozen_scoring.py']
    out.mkdir(parents=True);shutil.copytree(parent/'inputs',out/'inputs')
    shutil.copy2(scoring/'frozen_scoring.py',out/'frozen_scoring.py')
    shutil.copy2(__file__,out/'runner.py')
    config=read(parent/'ama.json')['models']['qwen35']
    write(out/'model_config.json',config)
    # Ensure the clinical question/history/answer-format text is identical to the original arm.
    cases=read(out/'inputs/cases.json')
    for row in cases:
        result=read(parent/'groups/without_pubmed'/row['id']/'repeat-01/result.json')
        attempt=parent/'groups/without_pubmed'/row['id']/'repeat-01'/result['attempts'][-1]['directory']
        report=next((attempt/'records/medthink').glob('*/report.json'))
        assert prompt(row['case'])==read(report)['prompt'],row['id']
    manifest={'created_at':now(),'arm':'direct_vlm','parent_experiment':str(parent),
        'parent_definition_sha256':sha(parent/'experiment.json'),'dataset':original.get('dataset','MedThinkVQA'),
        'source_path':original['source_path'],'source_sha256':original['source_sha256'],
        'case_count':50,'repeats':8,'expected_runs':400,'case_ids':original['case_ids'],
        'system_prompt':SYSTEM,'answer_instruction':ANSWER_INSTRUCTION,
        'input_policy':'All original images directly attached with the same question, clinical history, longitudinal interval and final-diagnosis instruction. No options, gold, discussion or dataset imaging findings enter the request.',
        'tools':None,'agent_loop':False,'single_completion_per_attempt':True,
        'thinking':True,'model_config_sha256':sha(out/'model_config.json'),
        'endpoints':[f'http://127.0.0.1:{p}/v1/chat/completions' for p in [8000,8001,8002,8003]],
        'request_timeout_seconds':600,'transport_attempts':3,
        'retry_policy':'Retry only transient connection/HTTP errors; never resample a returned invalid, truncated or low-scoring answer.',
        'parser_version':original_scoring['parser_version'],'metric':original['metric'],
        'source_files_sha256':{name:sha(out/name) for name in ['runner.py','frozen_scoring.py','model_config.json']},
        'input_sha256':original['input_sha256'],'parent_prompt_match_cases':50,
        'comparison_note':'Direct image access and the non-Agent system prompt differ by design. Other model generation parameters and frozen case inputs are preserved; this is a direct VLM baseline, not an isolated PubMed-only ablation.'}
    write(out/'experiment.json',manifest)
    write(out/'progress.json',{'status':'prepared','completed':0,'expected':400,'updated_at':now()})
    (out.parent/'medthink_direct_vlm_latest.txt').write_text(str(out)+'\n')
    return manifest


class Inputs:
    def __init__(self,root):
        self.root=Path(root);self.manifest=read(self.root/'experiment.json');self.config=read(self.root/'model_config.json')
        for name,digest in self.manifest['source_files_sha256'].items():
            if sha(self.root/name)!=digest:raise ValueError(f'Changed frozen source: {name}')
        for name,digest in self.manifest['input_sha256'].items():
            if sha(self.root/'inputs'/name)!=digest:raise ValueError(f'Changed frozen input: {name}')
        self.cases={c['id']:c for c in read(self.root/'inputs/cases.json')}
        spec=importlib.util.spec_from_file_location('direct_frozen_score',self.root/'frozen_scoring.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);self.score=module.score

    def payload(self,case_id):
        row=self.cases[case_id];parts=[{'type':'text','text':prompt(row['case'])}];images=[]
        for index,item in sorted(row['images'].items(),key=lambda x:int(x[0])):
            path=self.root/item['path'];raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise ValueError(f'Changed image: {path}')
            mime=mimetypes.guess_type(path.name)[0]
            if mime not in ['image/png','image/jpeg']:raise ValueError(f'Unsupported image: {path}')
            parts.extend([{'type':'text','text':f'Image {index}'},
                {'type':'image_url','image_url':{'url':f'data:{mime};base64,'+base64.b64encode(raw).decode()}}])
            images.append({'image_index':int(index),'path':item['path'],'sha256':item['sha256'],'bytes':len(raw)})
        options={k:v for k,v in self.config.items() if k not in ['base_url','api_key_env','tool_call_parser']}
        body={**options,'messages':[{'role':'system','content':self.manifest['system_prompt']},{'role':'user','content':parts}]}
        return body,images


class Pool:
    def __init__(self,endpoints):
        self.endpoints=endpoints;self.active=[0]*len(endpoints);self.cursor=0;self.lock=threading.Lock()
    @contextmanager
    def reserve(self):
        with self.lock:
            order=[(self.cursor+i)%len(self.endpoints) for i in range(len(self.endpoints))]
            index=min(order,key=lambda i:self.active[i]);self.active[index]+=1;self.cursor=(index+1)%len(order)
        try:yield self.endpoints[index]
        finally:
            with self.lock:self.active[index]-=1


def request(endpoint, raw, timeout, token):
    req=urllib.request.Request(endpoint,data=raw,headers={'Content-Type':'application/json','Authorization':'Bearer '+token},method='POST')
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=timeout) as response:return response.read()


def verify_checksums(folder):
    for name,digest in read(folder/'checksums.json').items():
        if sha(folder/name)!=digest:raise ValueError(f'Changed attempt file: {folder/name}')


def run_job(inputs,pool,case_id,repeat):
    root=inputs.root;job=root/'cases'/case_id/f'repeat-{repeat:02d}';job.mkdir(parents=True,exist_ok=True)
    if (job/'result.json').exists():
        if sha(job/'result.json')!=(job/'result.sha256').read_text().strip():raise ValueError('Changed completed result')
        result=read(job/'result.json')
        for a in result['attempts']:verify_checksums(job/a['directory'])
        return result
    body,images=inputs.payload(case_id);raw=encoded(body);attempts=[];final=None;began=time.monotonic()
    for attempt_index in range(1,inputs.manifest['transport_attempts']+1):
        folder=job/f'attempt-{attempt_index:02d}'
        if folder.exists():
            if not (folder/'outcome.json').exists():raise ValueError(f'Incomplete attempt retained; audit before resuming: {folder}')
            verify_checksums(folder);outcome=read(folder/'outcome.json')
        else:
            folder.mkdir();trace=folder/'trace.jsonl'
            write(folder/'input.json',{'case_id':case_id,'repeat':repeat,'system':body['messages'][0]['content'],
                'user_text':body['messages'][1]['content'][0]['text'],'images':images,
                'generation_parameters':{k:v for k,v in body.items() if k!='messages'},'tools':None,'agent_loop':False})
            with gzip.open(folder/'request.json.gz','wb') as f:f.write(raw)
            started=time.monotonic();reply=None;usage=None;finish=None;error=None;retryable=False;response_path=None
            with pool.reserve() as endpoint:
                event(trace,'model_request',step=1,endpoint=endpoint,payload_file='request.json.gz',
                    uncompressed_payload_sha256=hashlib.sha256(raw).hexdigest(),image_count=len(images),tools_supplied=False)
                try:
                    response=request(endpoint,raw,inputs.manifest['request_timeout_seconds'],os.environ.get(inputs.config['api_key_env'],'local'))
                    (folder/'response.json').write_bytes(response);response_path='response.json';data=json.loads(response)
                    choice=data['choices'][0];reply=choice['message'];usage=data.get('usage');finish=choice.get('finish_reason')
                    event(trace,'model_response',step=1,content=reply.get('content'),reasoning_content=reply.get('reasoning_content'),
                        usage=usage,finish_reason=finish,tool_calls=reply.get('tool_calls') or [],duration_ms=int((time.monotonic()-started)*1000))
                    if finish in ['length','max_tokens']:raise ValueError('Model generation reached the token limit')
                    if reply.get('tool_calls'):raise ValueError('Unexpected tool call in a tool-free completion')
                    if not isinstance(reply.get('content'),str) or not reply['content'].strip():raise ValueError('Final response has no nonempty text; reasoning alone is not an answer')
                except (urllib.error.URLError,TimeoutError,OSError,ValueError,KeyError,IndexError,TypeError) as exc:
                    status=getattr(exc,'code',None);error=f'{type(exc).__name__}: {str(exc)}'
                    retryable=status in [408,429,500,502,503,504] if status else isinstance(exc,(urllib.error.URLError,TimeoutError,OSError))
                    event(trace,'model_error',step=1,error=error,http_status=status,retryable=retryable)
                outcome={'status':'failed' if error else 'completed','answer':reply.get('content') if reply else None,
                    'error':error,'retryable':retryable,'endpoint':endpoint,'image_count':len(images),
                    'finish_reason':finish,'usage':usage,'response_file':response_path,'duration_seconds':time.monotonic()-started}
            event(trace,'run_end',status=outcome['status'],error=error)
            write(folder/'outcome.json',outcome)
            write(folder/'checksums.json',{str(p.relative_to(folder)):sha(p) for p in folder.iterdir() if p.is_file()})
        attempts.append({'directory':folder.name,**outcome});final=outcome
        if not final['retryable']:break
        if attempt_index<inputs.manifest['transport_attempts']:time.sleep(2**attempt_index)
    reference=inputs.cases[case_id]['reference']['correct_answer_text']
    scored=inputs.score({'answer':final['answer'],'status':final['status'],'error':final['error'],
                         'reference':{'correct_answer_text':reference}})
    result={'group':'direct_vlm','case_id':case_id,'repeat':repeat,'finished_at':now(),
        'attempts':attempts,'image_count':len(images),'tools_supplied':False,'agent_loop':False,
        'duration_seconds':time.monotonic()-began,**scored}
    result_bytes=encoded(result);(job/'result.sha256').write_text(hashlib.sha256(result_bytes).hexdigest()+'\n');write(job/'result.json',result)
    return result


def aggregate(manifest,results):
    cases=[];k=manifest['repeats'];expected=manifest['expected_runs']
    for case_id in manifest['case_ids']:
        rows=[r for r in results if r['case_id']==case_id]
        cases.append({'case_id':case_id,'completed':len(rows),'avg_at_8_f1':sum(r['f1'] for r in rows)/k if len(rows)==k else None,
            'scores':{str(r['repeat']):r['f1'] for r in rows}})
    return {'updated_at':now(),'status':'completed' if len(results)==expected else 'running',
        'group':'direct_vlm','completed':len(results),'expected':expected,
        'avg_at_8_f1':sum(r['f1'] for r in results)/expected if len(results)==expected else None,
        'completed_samples_mean_f1':sum(r['f1'] for r in results)/len(results) if results else None,
        'failures':dict(Counter(r['failure'] for r in results if r.get('failure'))),
        'fully_completed_cases':sum(c['completed']==k for c in cases),'cases':cases}


def run(root,workers,limit=None):
    root=Path(root).resolve();inputs=Inputs(root);pool=Pool(inputs.manifest['endpoints'])
    lock=(root/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=threading.Event()
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *_:stop.set())
    results=[]
    try:
        for path in sorted(root.glob('cases/*/repeat-*/result.json')):
            result=run_job(inputs,pool,path.parent.parent.name,int(path.parent.name.rsplit('-',1)[-1]));results.append(result)
        done={(r['case_id'],r['repeat']) for r in results}
        jobs=[(case,repeat) for repeat in range(1,inputs.manifest['repeats']+1) for case in inputs.manifest['case_ids'] if (case,repeat) not in done]
        if limit is not None:jobs=jobs[:limit]
        write(root/'process.json',{'pid':os.getpid(),'started_at':now(),'workers':workers,'mode':'single_completion_direct_images_no_tools','limit_new_jobs':limit})
        def persist():
            summary=aggregate(inputs.manifest,results);write(root/'summary.json',summary);write(root/'results.json',results)
            write(root/'progress.json',{k:summary[k] for k in ['status','completed','expected','updated_at']})
        persist();print(json.dumps({'event':'started','time':now(),'root':str(root),'workers':workers,'already_completed':len(results),'remaining_jobs':len(jobs)}),flush=True)
        jobs=iter(jobs)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            pending={}
            def submit():
                if stop.is_set():return
                job=next(jobs,None)
                if job:pending[executor.submit(run_job,inputs,pool,*job)]=job
            for _ in range(workers):submit()
            while pending:
                finished,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
                for future in finished:
                    pending.pop(future);result=future.result();results.append(result);persist()
                    print(json.dumps({'event':'sample_completed','time':now(),'case_id':result['case_id'],'repeat':result['repeat'],
                        'f1':result['f1'],'failure':result['failure'],'images':result['image_count'],'duration_seconds':result['duration_seconds'],'completed':len(results),'expected':inputs.manifest['expected_runs']}),flush=True)
                    submit()
        if len(results)<inputs.manifest['expected_runs']:
            write(root/'progress.json',{'status':'limited_validation_complete' if limit else 'stopped','completed':len(results),'expected':inputs.manifest['expected_runs'],'updated_at':now()})
    except BaseException as exc:
        stop.set();write(root/'progress.json',{'status':'stopped','completed':len(results),'expected':inputs.manifest['expected_runs'],'error':f'{type(exc).__name__}: {exc}','updated_at':now()});raise
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p=sub.add_parser('run');p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=8);p.add_argument('--limit',type=int)
    args=parser.parse_args()
    if args.command=='prepare':print(json.dumps(prepare(args.parent,args.out),ensure_ascii=False,indent=2))
    else:
        if args.workers<1 or (args.limit is not None and args.limit<1):raise ValueError('Workers/limit must be positive')
        run(args.out,args.workers,args.limit)


if __name__=='__main__':main()
