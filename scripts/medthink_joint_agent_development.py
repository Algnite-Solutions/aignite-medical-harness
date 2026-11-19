"""Matched shared-visual-context development. No validation access in this driver."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import unicodedata
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
import medthink_expert_controls as controls
from medthink_optimization_data import OptimizationDataset,OptimizationAppMixin
from medthink_joint_context import JointCaseContextAppMixin

W=Path('/Users/rongcanpei/Documents/ChatGPT/agent-GPU')
ORIGINAL_JUDGE_LOADER=base.load_judge
ORIGINAL_JUDGE_ANSWER=base.judge_answer

def prepare(parent,root,project,workers):
    parent,root,project=Path(parent).resolve(),Path(root).resolve(),Path(project).resolve()
    root.mkdir(parents=True,exist_ok=False)
    assert base.read(parent/'experiment.json')['partition']=='development'
    shutil.copy2(parent/'cases.json',root/'cases.json');shutil.copy2(parent/'source_cases.json',root/'source_cases.json')
    op=urllib.request.build_opener(urllib.request.ProxyHandler({}));identities={}
    for port in (18206,18306):
        with op.open(f'http://127.0.0.1:{port}/health',timeout=15) as response:d=json.load(response)
        assert d['service_version']=='domain-confidence-joint-context-v1.1' and d['status']=='ready'
        identities[str(port)]=d
    base.write_json(root/'shared_visual_backend_identities.json',identities)
    canonical=project/'runs/analyses/development100_shared_adjudication_20261103/results.json'
    shutil.copy2(canonical,root/'existing_canonical_verdicts.json')
    direct=root/'arms/direct_vlm';direct.mkdir(parents=True)
    original=base.read(parent/'arms/direct_vlm/results.json');lookup={r['case_id']:r for r in base.read(canonical) if r['method']=='direct_vlm'}
    rows=[]
    for row in original:
        source=parent/'arms/direct_vlm/cases'/row['case_id']/'result.json'
        rows.append({**row,'original_judge':row['judge'],'judge':lookup[row['case_id']]['judge'],
            'reused_existing_direct_generation':True,'original_result':str(source),'original_result_sha256':base.sha(source)})
    base.write_json(direct/'results.json',rows);base.write_json(direct/'progress.json',{'status':'completed_reused','completed':100,'expected':100,'active':{}})
    arm=root/'arms/agent_no_confidence';arm.mkdir(parents=True)
    shutil.copy2(root/'cases.json',arm/'cases.json');shutil.copytree(project/'src/ama',arm/'snapshot/src/ama',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (arm/'snapshot/scripts').mkdir()
    for name in ('medthink_joint_agent_development.py','medthink_joint_context.py','medthink_optimization_data.py','medthink_expert_pass1.py','medthink_expert_controls.py','medthink_llm_judge.py','medthink_evidence_dropout_probe.py'):
        shutil.copy2(project/'scripts'/name,arm/'snapshot/scripts'/name)
    old=base.read(parent/'arms/agent_no_confidence/experiment.json');config_hashes={}
    for i,port in enumerate((18206,18306)):
        setting=base.read(parent/'arms/agent_no_confidence'/f'ama-{i}.json')
        for v in setting['models'].values():v['base_url']=f'http://127.0.0.1:{port}/v1'
        setting['image_analysis_service']['base_url']=f'http://127.0.0.1:{port}'
        setting.pop('evidence_aggregation_service',None)
        base.write_json(arm/f'ama-{i}.json',setting);config_hashes[f'ama-{i}.json']=base.sha(arm/f'ama-{i}.json')
        if i==0:base.write_json(arm/'ama.json',setting)
    manifest={**old,'created_at':base.now(),'workers':workers,'source_path':str(root/'source_cases.json'),
        'source_sha256':base.sha(root/'source_cases.json'),'partition':'development','arm':'agent_no_confidence',
        'endpoints':['http://127.0.0.1:18206','http://127.0.0.1:18306'],'endpoint':'http://127.0.0.1:18206',
        'cases_sha256':base.sha(arm/'cases.json'),'config_sha256':base.sha(arm/'ama.json'),
        'gateway_config_sha256':config_hashes,'snapshot_sha256':base.tree(arm/'snapshot'),
        'shared_visual_context':'Both Agent arms will use identical original clinical input, all original case images as context for one primary-image query, and safe modality/submodality. No reference/title/caption/findings metadata.',
        'judge_verdict_cache':str(root/'canonical_judgments'),'prior_canonical_verdicts':str(root/'existing_canonical_verdicts.json'),
        'prior_canonical_sha256':base.sha(root/'existing_canonical_verdicts.json')}
    base.write_json(arm/'experiment.json',manifest);base.write_json(arm/'progress.json',{'status':'prepared','completed':0,'expected':100,'active':{}})
    base.write_json(root/'protocol.json',{'created_at':base.now(),'partition':'development','case_count':100,'expected_rows':300,
        'direct_vlm':'Reuse the exact existing100 original full-image direct generations; images, clinical question, direct system and sampling unchanged.',
        'control':'Eight shared joint-context experts; confidence hidden; no decision tool.',
        'treatment_pending':'Same eight joint-context experts plus answer-level confidence MBR. Four fresh whole-case diagnostic reviews per session, with BERT scores targeting those complete answers. Algorithm must be frozen before dispatch.',
        'validation_used':False,'cases_sha256':base.sha(root/'cases.json'),
        'shared_visual_backend_identities_sha256':base.sha(root/'shared_visual_backend_identities.json'),
        'isolation_requirement':'Treatment must use byte-identical shared visual client, image catalog, joint-context profile and server weights. No exclusive access to case images.',
        'compute_limitation':'Decision-tool reviews add inference. Report actual costs and uniform-MBR selection ablation; do not attribute all gains to confidence alone.'})
    base.write_json(root/'progress.json',{'status':'preparing_treatment','completed':100,'expected':300,'active':{},'groups':{'direct_vlm':base.read(direct/'progress.json'),'agent_no_confidence':base.read(arm/'progress.json'),'answer_mbr_agent':{'status':'not_prepared','completed':0,'expected':100}}})
    return arm

def run_control(root,*,app_class=None,model_class=None):
    root=Path(root).resolve();m=base.read(root/'experiment.json')
    assert m['partition']=='development' and base.sha(m['prior_canonical_verdicts'])==m['prior_canonical_sha256']
    base.BatchDataset=lambda p,n:OptimizationDataset(p,m['image_endpoints'],'development')
    # Retry only verified source-image transport, never a returned diagnosis.
    original_row=OptimizationDataset.row;limit=threading.BoundedSemaphore(8)
    def row(self,key):
        for attempt in range(4):
            try:
                with limit:return original_row(self,key)
            except OSError as exc:
                message=str(exc).lower()
                if attempt==3 or any(s in message for s in ('digest differs','bytes differ')):raise
                time.sleep(2**attempt)
    OptimizationDataset.row=row
    class App(JointCaseContextAppMixin,OptimizationAppMixin,controls.NoConfidenceApp):pass
    base.WebApp=app_class or App;base.RecordedModel=model_class or controls.NoConfidenceModel
    def judge_loader(root):
        judge=ORIGINAL_JUDGE_LOADER(root);judge.GENERATION={**judge.GENERATION,'max_tokens':32768};return judge
    base.load_judge=judge_loader
    canonical={}
    for r in base.read(m['prior_canonical_verdicts']):
        key=(r['case_id'],' '.join(unicodedata.normalize('NFKC',r.get('prediction') or '').casefold().split()))
        canonical[key]=r['judge']
    cache=Path(m['judge_verdict_cache']);cache.mkdir(parents=True,exist_ok=True);mutex=threading.Lock();locks={}
    def judge_answer(folder,result,case,manifest,judge):
        if result.get('failure') or not result.get('prediction'):
            return ORIGINAL_JUDGE_ANSWER(folder,result,case,manifest,judge)
        key=(case['case_id'],' '.join(unicodedata.normalize('NFKC',result.get('prediction') or '').casefold().split()))
        digest=hashlib.sha256(json.dumps(key).encode()).hexdigest();target=cache/digest
        with mutex:lock=locks.setdefault(digest,threading.Lock())
        target.mkdir(exist_ok=True)
        with lock,(target/'verdict.lock').open('a') as process_lock:
            fcntl.flock(process_lock,fcntl.LOCK_EX)
            if (target/'judgment.json').exists():value=base.read(target/'judgment.json')
            elif key in canonical and canonical[key]['status']=='judged':
                target.mkdir(exist_ok=True);value={**canonical[key],'reused_canonical_verdict':True};base.write_json(target/'judgment.json',value)
            else:
                target.mkdir(exist_ok=True);value=ORIGINAL_JUDGE_ANSWER(target,result,case,manifest,judge)
        value={**value,'shared_verdict_cache':str(target)};base.write_json(folder/'judgment.json',value);return value
    base.judge_answer=judge_answer
    from medthink_evidence_dropout_probe import policy
    policy(root)
    base.run(root)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run-control']);p.add_argument('--out',type=Path,required=True);p.add_argument('--parent',type=Path);p.add_argument('--project',type=Path,default=Path.cwd());p.add_argument('--workers',type=int,default=32);a=p.parse_args()
    if a.action=='prepare':print(prepare(a.parent,a.out,a.project,a.workers))
    else:run_control(a.out)
