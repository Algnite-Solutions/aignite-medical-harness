"""Development-only fixed-observation decision probe. Not Agent pass@1."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import threading
import time
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
WORKSPACE=Path('/Users/rongcanpei/Documents/ChatGPT/agent-GPU')


def module(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


def policy(out):
    sys.path.insert(0,str(WORKSPACE/'bert-confidence-alignment'))
    from remote import transport
    transport.ports.update(base.read(WORKSPACE/'modality-confidence-experts/integration/connections.json'))
    for workflow in ('63450194','63360322'):
        code='''import pathlib,json,time,psutil
p=pathlib.Path('/root/gpu-resource-watch/occupancy_override.json');d=json.loads(p.read_text())
d.update(mode='batch_inference',experiment=EXPERIMENT,reason='Fixed-state development decision probe',updated_at=time.time())
tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(p)
owned={}
for proc in psutil.process_iter(['cmdline']):
 if '/ossfs/workspace/gpu_load_test.py' in (proc.info['cmdline'] or []):
  try:owned[proc.pid]=proc;owned.update({c.pid:c for c in proc.children(recursive=True)})
  except psutil.NoSuchProcess:pass
for proc in owned.values():
 try:proc.terminate()
 except psutil.NoSuchProcess:pass
gone,alive=psutil.wait_procs(list(owned.values()),timeout=10)
assert not [x.pid for x in alive if x.is_running() and x.status()!=psutil.STATUS_ZOMBIE]
print(json.dumps({'policy':d,'stopped_verified_occupancy_pids':list(owned)}))
'''.replace('EXPERIMENT',repr(str(out)))
        base.write_json(out/f'deployment_{workflow}.json',json.loads(transport.command(workflow,'python3 -c '+shlex.quote(code))))


def prepare(parent,out):
    parent,out=Path(parent).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    assert base.read(parent/'experiment.json')['partition']=='development'
    assert base.read(parent/'progress.json')['completed']==300
    (out/'snapshot/scripts').mkdir(parents=True)
    for p in (Path(__file__),Path(base.__file__),parent/'snapshot/scripts/medthink_llm_judge.py'):
        shutil.copy2(p,out/'snapshot/scripts'/p.name)
    shutil.copytree(parent/'snapshot/src',out/'snapshot/src')
    shutil.copy2(WORKSPACE/'modality-confidence-experts/evidence_dropout.py',out/'snapshot/evidence_dropout.py')
    shutil.copy2(parent/'cases.json',out/'cases.json')
    jobs=[];hashes={}
    for item in base.read(parent/'cases.json'):
        case_id=item['case_id'];traces=list((parent/'arms/reliability_agent/cases'/case_id/'records').glob('*/trace.jsonl'))
        if len(traces)!=1:raise ValueError('Expected one saved trajectory per case')
        p=traces[0];hashes[str(p)]=base.sha(p);clinical=None;sources={}
        for line in p.read_text().splitlines():
            event=json.loads(line)
            if event['kind']=='tool_result' and event.get('name')=='EvidenceAggregator':
                request=event.get('metadata',{}).get('request') or {}
                if request.get('clinical_input'):clinical=request['clinical_input']
                for row in request.get('trusted_evidence',[]):sources[row['evidence_id']]=row
        if clinical is None:raise ValueError('Missing original clinical input')
        jobs.append({'case_id':case_id,'clinical':clinical,'sources':list(sources.values())})
    base.write_json(out/'jobs.json',jobs);base.write_json(out/'source_trace_checksums.json',hashes)
    base.write_json(out/'manifest.json',{'created_at':base.now(),'parent':str(parent),'cases':len(jobs),
        'expected':len(jobs)*2,'variants':['confidence_dropout','confidence_blind_all_evidence'],
        'samples_per_variant':4,'development_only':True,'validation_used':False,
        'interpretation':'A decision-only diagnostic probe on fixed observations from the earlier confidence-guided trajectories, not newly measured Agent pass@1. Identical full-evidence proposals are reused across variants with common random seeds. Four proposals per method and one diagnosis-equivalence clustering call; all raw outputs retained.',
        'causal_limitation':'Observations were acquired by the earlier reliability Agent. This is a conditional fixed-state comparison, not randomized end-to-end evaluation.',
        'missing_confidence_policy':'Unknown scores use retention0.5, explicitly flagged; full-evidence proposal always includes all observations.',
        'endpoints':['http://127.0.0.1:18205','http://127.0.0.1:18305'],
        'snapshot_sha256':base.tree(out/'snapshot'),'jobs_sha256':base.sha(out/'jobs.json'),
        'cases_sha256':base.sha(out/'cases.json')})
    base.write_json(out/'progress.json',{'status':'prepared','completed':0,'expected':len(jobs)*2,'active':{}})


class Calls:
    def __init__(self,out,endpoints):
        self.out=out;self.endpoints=endpoints;self.lock=threading.Lock();self.loads=[0]*len(endpoints)
        self.locks={};self.capacity=threading.BoundedSemaphore(64)
    def request(self,payload):
        digest=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        folder=self.out/'wire'/digest;folder.mkdir(parents=True,exist_ok=True)
        with self.lock:lock=self.locks.setdefault(digest,threading.Lock())
        with lock:
            if (folder/'response.json').exists():return base.read(folder/'response.json'),digest
            base.write_json(folder/'request.json',payload)
            opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with self.capacity:
                with self.lock:
                    index=min(range(len(self.loads)),key=lambda i:self.loads[i]);self.loads[index]+=1
                try:
                    endpoint=self.endpoints[index]
                    base.write_json(folder/'route.json',{'endpoint':endpoint,'request_id':digest[:32]})
                    for attempt in range(3):
                        req=urllib.request.Request(endpoint+'/v1/chat/completions',data=json.dumps(payload).encode(),
                            headers={'Content-Type':'application/json','Idempotency-Key':digest[:32]})
                        try:
                            with opener.open(req,timeout=600) as response:raw=json.load(response)
                            base.write_json(folder/'response.json',raw);return raw,digest
                        except (OSError,TimeoutError) as exc:
                            status=getattr(exc,'code',None);base.write_json(folder/f'error-{attempt}.json',{'error':str(exc),'http_status':status})
                            if attempt==2 or status not in (None,408,429,500,502,503,504):raise
                            time.sleep(2**attempt)
                finally:
                    with self.lock:self.loads[index]-=1


def run(out,workers):
    out=Path(out).resolve();manifest=base.read(out/'manifest.json')
    assert base.tree(out/'snapshot')==manifest['snapshot_sha256']
    assert base.sha(out/'jobs.json')==manifest['jobs_sha256'] and base.sha(out/'cases.json')==manifest['cases_sha256']
    spec=module(out/'snapshot/evidence_dropout.py','frozen_evidence_dropout')
    judge=base.load_judge(out);judge.GENERATION={**judge.GENERATION,'max_tokens':32768}
    if manifest.get('wait_for'):
        previous=Path(manifest['wait_for'])
        while True:
            status=base.read(previous/'progress.json')
            if status['status']=='completed' and status['completed']==status['expected']:break
            if status['status'] in ('driver_failed','failed','stopped'):raise RuntimeError('Previous diagnostic stage did not complete')
            base.write_json(out/'progress.json',{'status':'waiting_for_previous_stage','completed':0,'expected':manifest['expected'],
                'active':{},'previous':str(previous),'previous_completed':status['completed'],'updated_at':base.now()})
            time.sleep(10)
    policy(out)
    api=Calls(out,manifest['endpoints']);cases={x['case_id']:x for x in base.read(out/'cases.json')}
    rows=[];active={};mutex=threading.Lock()
    def save():
        groups={}
        for variant in manifest['variants']:
            selected=[r for r in rows if r['variant']==variant]
            groups[variant]={'completed':len(selected),'expected':manifest['cases'],
                'correct':sum(r['judge']['score'] for r in selected),
                'mean_f1':sum(r['f1'] for r in selected)/len(selected) if selected else None}
        base.write_json(out/'results.json',rows)
        base.write_json(out/'progress.json',{'status':'completed' if len(rows)==manifest['expected'] else 'running',
            'completed':len(rows),'expected':manifest['expected'],'active':active,'groups':groups,'updated_at':base.now()})
    def work(job):
        case_id=job['case_id'];case=cases[case_id];root=out/'cases'/case_id;root.mkdir(parents=True,exist_ok=True)
        with mutex:active[case_id]={'stage':'diagnostic proposals','started_at':base.now()};save()
        results=[]
        for variant in manifest['variants']:
            folder=root/variant;folder.mkdir(exist_ok=True);path=folder/'result.json'
            if path.exists():
                value=base.read(path);results.append(value)
                with mutex:rows.append(value);save()
                continue
            plan=spec.make_plan(job['clinical'],job['sources'],samples=manifest['samples_per_variant'],blind=variant=='confidence_blind_all_evidence')
            base.write_json(folder/'plan.json',plan)
            def propose(p):
                try:
                    raw,digest=api.request(spec.proposal_payload(job['clinical'],job['sources'],p))
                    return {'parsed':spec.parse_proposal(raw,p['evidence_ids']),'request_sha256':digest,'sample':p['sample']}
                except Exception as exc:return {'parsed':None,'error':str(exc),'sample':p['sample']}
            with ThreadPoolExecutor(max_workers=4) as pool:proposals=list(pool.map(propose,plan))
            base.write_json(folder/'proposals.json',proposals);values=[r['parsed'] for r in proposals]
            valid={f'P{i}':v for i,v in enumerate(values) if v is not None}
            try:
                if len(valid)>1:
                    raw,digest=api.request(spec.cluster_payload(values));groups=json.loads(raw['choices'][0]['message']['content'])['groups']
                    selection=spec.choose(values,groups);selection['clustering_request_sha256']=digest
                else:selection=spec.choose(values,[[i] for i in valid])
            except Exception as exc:
                groups={}
                for i,v in valid.items():groups.setdefault(' '.join(v['diagnosis'].lower().split()),[]).append(i)
                selection=spec.choose(values,list(groups.values()));selection['clustering_error']=str(exc)
                selection['fallback']='Exact normalized diagnoses only; no new model draw'
            base.write_json(folder/'selection.json',selection)
            prediction=selection['selected'];failure=None if prediction else 'no_valid_proposal'
            judgment=base.judge_answer(folder,{'prediction':prediction,'failure':failure,'reference':case['reference']['correct_answer_text']},
                case,{'endpoint':manifest['endpoints'][int(hashlib.sha256(case_id.encode()).hexdigest()[:2],16)%2]},judge)
            value={'case_id':case_id,'variant':variant,'prediction':prediction,'failure':failure,
                'judge':judgment,'f1':base.token_f1(prediction,case['reference']['correct_answer_text']) if prediction else 0.,
                'selection':selection,'invalid_proposals':sum(v is None for v in values),'finished_at':base.now()}
            base.write_json(path,value);results.append(value)
            with mutex:rows.append(value);save()
        with mutex:active.pop(case_id,None);save()
        return results
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(work,job) for job in base.read(out/'jobs.json')]):future.result()
    with mutex:save()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--parent',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=24)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.parent,a.out)
    else:run(a.out,a.workers)
