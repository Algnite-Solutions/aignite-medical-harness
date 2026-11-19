"""Isolated development/validation driver; all three arms share contextual visual tools."""
from __future__ import annotations
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
import medthink_expert_controls as controls
from medthink_optimization_data import OptimizationDataset,OptimizationAppMixin
from ama.reliability_aggregation_tools import ReliabilityAggregationApp
from ama.image_catalog import safe_image_metadata
from ama.web_medthink import QUESTION

ARMS=('direct_vlm','agent_no_confidence','reliability_agent')
WORKSPACE=Path('/Users/rongcanpei/Documents/ChatGPT/agent-GPU')
ORIGINAL_JUDGE=base.load_judge


def prepare(root,project,split,workers,wait_for=None,decision_lock=None):
    root,project=Path(root).resolve(),Path(project).resolve()
    if split=='validation' and (not decision_lock or not Path(decision_lock).is_file()):
        raise ValueError('A frozen development decision lock is required before validation')
    root.mkdir(parents=True,exist_ok=False)
    source=WORKSPACE/'modality-confidence-experts/integration/optimization_data/cases.json'
    shutil.copy2(source,root/'source_cases.json')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    identities={}
    for port in (18203,18303,18204,18304,18205,18305):
        with opener.open(f'http://127.0.0.1:{port}/health',timeout=10) as response:identity=json.load(response)
        if port in (18203,18303):assert identity['cases_sha256']==base.sha(root/'source_cases.json')
        elif port in (18204,18304):
            assert identity['source_sha256']['reliability_likelihood.py']==base.sha(WORKSPACE/'modality-confidence-experts/reliability_likelihood.py')
            assert identity['source_sha256']['probability_projection.py']==base.sha(WORKSPACE/'modality-confidence-experts/probability_projection.py')
        else:assert len(identity['replicas'])==4 and all(r['ready'] for r in identity['replicas'])
        identities[str(port)]=identity
    base.write_json(root/'backend_identities.json',identities)
    records=[r for r in base.read(source) if r['split']==split]
    cases=[]
    for r in records:
        row=r['row'];images=[];by_path={im['path']:im for im in r['images']}
        for index in range(1,50):
            path=row.get(f'image_{index:02d}_path')
            if not path:continue
            image=by_path[path]
            images.append({'index':index,'label':f'影像 {index:02d}',
                **safe_image_metadata({'modality':row.get(f'image_{index:02d}_modality'),'sub_modality':row.get(f'image_{index:02d}_sub_modality')}),
                'size_bytes':image['bytes'],'url':f'/api/medthink/cases/{r["case_id"]}/images/{index}',
                'sha256':image['sha256'],'suffix':Path(path).suffix.lower()})
        case={'id':r['case_id'],'number':int(r['case_id'].rsplit('-',1)[-1]),
            'clinical_history':row.get('CLINICAL_HISTORY') or '', 'imaging_findings':row.get('IMAGING_FINDINGS') or '',
            'question':QUESTION,'is_longitudinal':bool(row.get('is_longitudinal')),'timepoint_count':row.get('timepoint_count'),
            'interval_text':row.get('interval_text') or '', 'declared_image_count':row['image_count'],
            'images':[{k:v for k,v in im.items() if k not in ('sha256','suffix')} for im in images]}
        reference={k:row.get(k) or '' for k in ('title','correct_answer','correct_answer_text','discussion','ICD Chapter','ICD Block','ICD Category')}
        cases.append({'case_id':r['case_id'],'case':case,'reference':reference,'images':images,
                      'source_row':r['source_row'],'source_partition':split})
    base.write_json(root/'cases.json',cases)
    shutil.copytree(project/'src/ama',root/'snapshot/src/ama',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (root/'snapshot/scripts').mkdir()
    names=['medthink_optimization.py','medthink_optimization_data.py','medthink_expert_pass1.py','medthink_expert_controls.py','medthink_llm_judge.py']
    for name in names:shutil.copy2(project/'scripts'/name,root/'snapshot/scripts'/name)
    server=root/'snapshot/server';server.mkdir()
    for name in ('confidence_service.py','confidence_context_service.py','evidence_aggregator.py','probability_projection.py','reliability_likelihood.py','reliability_aggregation_service.py','optimization_data_service.py'):
        shutil.copy2(WORKSPACE/'modality-confidence-experts'/name,server/name)
    if decision_lock:shutil.copy2(decision_lock,root/'decision_lock.json')
    config=base.read(project/'ama.confidence.json')
    for arm in ARMS:
        target=root/'arms'/arm;target.mkdir(parents=True)
        shutil.copytree(root/'snapshot',target/'snapshot')
        shutil.copy2(root/'cases.json',target/'cases.json')
        config_shas={}
        for i,(port,aggregation) in enumerate(((18205,18204),(18305,18304))):
            setting=copy.deepcopy(config)
            for v in setting['models'].values():v['base_url']=f'http://127.0.0.1:{port}/v1'
            setting['image_analysis_service']['base_url']=f'http://127.0.0.1:{port}'
            setting['evidence_aggregation_service']={'base_url':f'http://127.0.0.1:{aggregation}'}
            setting['server_model_pool']={'workflow':'63450194' if i==0 else '63360322','model':'Qwen3.5-9B','replicas':4,'routing':'Health checks, least-inflight then round-robin within host'}
            base.write_json(target/f'ama-{i}.json',setting)
            config_shas[f'ama-{i}.json']=base.sha(target/f'ama-{i}.json')
            if i==0:base.write_json(target/'ama.json',setting)
        parent=base.read(project/'runs/experiments/medthink500_expert_confidence_pass1_20261103_165622/experiment.json')
        manifest={**parent,'created_at':base.now(),'source_path':str(root/'source_cases.json'),
            'source_sha256':base.sha(root/'source_cases.json'),'split':'train-derived-'+split,
            'selection':'Frozen seeded source-case selection, exact-image isolated from all720 test cases and across development/validation',
            'case_count':len(cases),'case_ids':[r['case_id'] for r in cases],'workers':workers,
            'endpoints':['http://127.0.0.1:18205','http://127.0.0.1:18305'],'endpoint':'http://127.0.0.1:18205',
            'image_endpoints':['http://127.0.0.1:18203','http://127.0.0.1:18303'],
            'partition':split,'arm':arm,'direct_system':controls.DIRECT_SYSTEM,
            'judge_max_tokens':32768,'occupancy_policy':'OFF while any arm performs actual inference; restore when all arms terminate and GPUs are idle',
            'shared_visual_context':'Both Agent arms automatically supply identical original clinical input and selected controlled image modality/submodality to each visual tool. No captions/findings/reference diagnosis supplied.',
            'fusion_internal_measurement':'Two deterministic label-order measurements of one-token constrained class probabilities, nonthinking, no image pixels. MainAgent and visual experts remain Thinking=true with original official sampling.',
            'snapshot_sha256':base.tree(target/'snapshot'),'cases_sha256':base.sha(target/'cases.json'),
            'config_sha256':base.sha(target/'ama.json'),'gateway_config_sha256':config_shas}
        base.write_json(target/'experiment.json',manifest)
        base.write_json(target/'progress.json',{'status':'prepared','completed':0,'expected':len(cases),'active':{}})
    master={'created_at':base.now(),'partition':split,'case_count':len(cases),'arms':list(ARMS),
        'expected':len(cases)*len(ARMS),'workers_per_arm':workers,'wait_for':str(Path(wait_for).resolve()) if wait_for else None,
        'snapshot_sha256':base.tree(root/'snapshot'),'source_cases_sha256':base.sha(root/'source_cases.json'),
        'cases_sha256':base.sha(root/'cases.json'),'decision_lock_sha256':base.sha(root/'decision_lock.json') if decision_lock else None,
        'backend_identities_sha256':base.sha(root/'backend_identities.json'),
        'comparison':'Same cases and one trajectory/completion per case. Frozen code/config for each arm; paired statistics, all failures retained. Source modifications affect both Agent controls equally.',
        'validation_policy':'Develop on the100 development cases only. Freeze a selected version and its scoring parameters before evaluating the200 validation cases. A failed validation is reported, not used for undisclosed repeated tuning.'}
    base.write_json(root/'experiment.json',master);base.write_json(root/'progress.json',{'status':'prepared','completed':0,'expected':master['expected'],'active':{}})
    return master


def judge_loader(root):
    judge=ORIGINAL_JUDGE(root);judge.GENERATION={**judge.GENERATION,'max_tokens':32768};return judge


def configure_arm(root):
    root=Path(root).resolve();manifest=base.read(root/'experiment.json');arm=manifest['arm']
    base.BatchDataset=lambda path,count:OptimizationDataset(path,manifest['image_endpoints'],manifest['partition'])
    base.load_judge=judge_loader
    if arm=='direct_vlm':base.run_case=controls.direct_case
    elif arm=='agent_no_confidence':
        class App(OptimizationAppMixin,controls.NoConfidenceApp):pass
        base.WebApp=App;base.RecordedModel=controls.NoConfidenceModel
    else:
        class App(OptimizationAppMixin,ReliabilityAggregationApp):pass
        base.WebApp=App
    return manifest


def run_arm(root):
    configure_arm(root)
    base.run(root)


def preflight_arm(root):
    root=Path(root).resolve();manifest=configure_arm(root)
    cases=base.read(root/'cases.json')
    item=min(cases,key=lambda r:(len(r['images']),r['case_id']))
    assignment=root/'cases'/item['case_id']/'gateway.json';assignment.parent.mkdir(parents=True,exist_ok=True)
    setting={**manifest,'endpoint':manifest['endpoints'][0],'config_filename':'ama-0.json'}
    base.write_json(assignment,{'index':0,'endpoint':setting['endpoint']})
    dataset=OptimizationDataset(manifest['source_path'],manifest['image_endpoints'],manifest['partition'])
    os.environ.setdefault('AISTUDIO_API_KEY','local')
    judge=judge_loader(root)
    result=base.run_case(root,item,dataset,setting,judge)
    base.write_json(root/'preflight_result.json',result)
    return result


def policy(root):
    sys.path.insert(0,str(WORKSPACE/'bert-confidence-alignment'))
    from remote import transport as transport
    import shlex
    transport.ports.update(base.read(WORKSPACE/'modality-confidence-experts/integration/connections.json'))
    for workflow in ('63450194','63360322'):
        code=f'''import pathlib,json,time,psutil
r=pathlib.Path('/root/gpu-resource-watch');p=r/'occupancy_override.json'
d=json.loads(p.read_text());d.update(mode='batch_inference',experiment={str(root)!r},reason='Isolated three-arm confidence optimization',updated_at=time.time());tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d));tmp.replace(p)
stopped=[];owned={{}}
for proc in psutil.process_iter(['cmdline']):
 if '/ossfs/workspace/gpu_load_test.py' in (proc.info['cmdline'] or []):
  try:
   stopped.append(proc.pid);owned[proc.pid]=proc;owned.update({{c.pid:c for c in proc.children(recursive=True)}})
  except psutil.NoSuchProcess:pass
for proc in owned.values():
 try:proc.terminate()
 except psutil.NoSuchProcess:pass
gone,alive=psutil.wait_procs(list(owned.values()),timeout=10)
assert not [p.pid for p in alive if p.is_running() and p.status()!=psutil.STATUS_ZOMBIE], 'Occupancy worker did not exit'
print(json.dumps({{'policy':d,'verified_occupancy_stopped':stopped}}))'''
        value=transport.command(workflow,'python3 -c '+shlex.quote(code))
        base.write_json(root/f'deployment_{workflow}.json',json.loads(value))


def run(root):
    root=Path(root).resolve();manifest=base.read(root/'experiment.json')
    lock=(root/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if base.tree(root/'snapshot')!=manifest['snapshot_sha256']:raise ValueError('Frozen implementation changed')
    if base.sha(root/'source_cases.json')!=manifest['source_cases_sha256'] or base.sha(root/'backend_identities.json')!=manifest['backend_identities_sha256']:
        raise ValueError('Frozen data or backend identity record changed')
    stop=threading.Event();signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    previous=Path(manifest['wait_for']) if manifest.get('wait_for') else None
    while previous:
        status=base.read(previous/'progress.json')
        if status['status']=='completed' and status['completed']==status['expected'] and not status.get('active'):break
        if status['status'] in ('stopped','driver_failed','failed'):raise RuntimeError('Previous experiment did not complete normally')
        if stop.is_set():
            base.write_json(root/'progress.json',{'status':'stopped','completed':0,'expected':manifest['expected'],'active':{},'reason':'Stopped before batch dispatch','updated_at':base.now()})
            return
        base.write_json(root/'progress.json',{'status':'waiting_for_previous_experiment','completed':0,'expected':manifest['expected'],'active':{},'previous_completed':status['completed'],'updated_at':base.now()})
        time.sleep(10)
    policy(root)
    children={}
    for arm in ARMS:
        target=root/'arms'/arm;cmd=[sys.executable,str(target/'snapshot/scripts/medthink_optimization.py'),'run-arm','--out',str(target)]
        env=os.environ.copy();env['PYTHONPATH']=str(target/'snapshot/src')
        p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=(target/'runner.log').open('ab'),stderr=subprocess.STDOUT,env=env)
        children[arm]=p;base.write_json(target/'launch.json',{'pid':p.pid,'command':cmd})
    while True:
        groups={arm:base.read(root/'arms'/arm/'progress.json') for arm in ARMS}
        completed=sum(v['completed'] for v in groups.values());active={}
        for arm,g in groups.items():active.update({arm+'/'+k:v for k,v in g.get('active',{}).items()})
        alive=any(p.poll() is None for p in children.values())
        status='completed' if completed==manifest['expected'] and not alive else 'running' if alive else 'driver_failed'
        base.write_json(root/'progress.json',{'status':status,'completed':completed,'expected':manifest['expected'],'active':active,'groups':groups,'updated_at':base.now()})
        base.write_json(root/'child_processes.json',{arm:{'pid':p.pid,'exit_code':p.poll()} for arm,p in children.items()})
        if stop.is_set():
            for p in children.values():
                if p.poll() is None:p.terminate()
        if not alive:break
        time.sleep(10)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','run-arm','preflight-arm']);p.add_argument('--out',type=Path,required=True);p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--split',choices=['development','validation'],default='development');p.add_argument('--workers',type=int,default=16);p.add_argument('--wait-for',type=Path);p.add_argument('--decision-lock',type=Path)
    a=p.parse_args()
    if a.action=='prepare':
        manifest=prepare(a.out,a.project,a.split,a.workers,a.wait_for,a.decision_lock)
        print(json.dumps({'root':str(a.out.resolve()),'partition':manifest['partition'],'cases':manifest['case_count'],'arms':manifest['arms'],'expected':manifest['expected']}))
    elif a.action=='run-arm':run_arm(a.out)
    elif a.action=='preflight-arm':print(json.dumps(preflight_arm(a.out)))
    else:run(a.out)
