"""One shared verdict for identical case/diagnosis pairs across development arms.

Only unresolved transport/format failures or conflicting existing binary verdicts
get one fresh adjudication. Never regenerate a diagnosis or fish for a verdict.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import unicodedata
sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
from medthink_evidence_dropout_probe import policy
from report_evidence_aggregation import compare

def norm(x):return ' '.join(unicodedata.normalize('NFKC',x or '').casefold().split())

def run(parent,probes,out):
    parent,out=Path(parent).resolve(),Path(out).resolve();probes=[Path(p).resolve() for p in probes]
    assert base.read(parent/'progress.json')['completed']==300
    assert all(base.read(r/'progress.json')['status']=='completed' for r in probes)
    out.mkdir(parents=True,exist_ok=True)
    (out/'snapshot/scripts').mkdir(parents=True,exist_ok=True)
    shutil.copy2(parent/'snapshot/scripts/medthink_llm_judge.py',out/'snapshot/scripts/medthink_llm_judge.py')
    cases={r['case_id']:r for r in base.read(parent/'cases.json')};rows=[];checksums={}
    for arm in ('direct_vlm','agent_no_confidence','reliability_agent'):
        for path in sorted((parent/'arms'/arm/'cases').glob('*/result.json')):
            row=base.read(path);rows.append({**row,'method':arm,'source_result':str(path)})
            checksums[str(path)]=base.sha(path)
    for root in probes:
        for path in sorted(root.glob('cases/*/*/result.json')):
            row=base.read(path);rows.append({**row,'method':root.name+'/'+row['variant'],'source_result':str(path)})
            checksums[str(path)]=base.sha(path)
    assert len(rows)==700 and len({r['method'] for r in rows})==7
    groups={}
    for row in rows:
        key=hashlib.sha256((row['case_id']+'\0'+norm(row['prediction'])).encode()).hexdigest()
        row['shared_verdict_id']=key;groups.setdefault(key,[]).append(row)
    jobs=[];verdicts={};conflicts=[]
    for key,items in groups.items():
        valid=[r for r in items if r['judge']['status']=='judged']
        scores={r['judge']['score'] for r in valid}
        if len(scores)>1:
            conflicts.append({'key':key,'case_id':items[0]['case_id'],'prediction':items[0]['prediction'],
                              'original_verdicts':[{'method':r['method'],'judge':r['judge']} for r in items]})
        if len(scores)==1:
            verdicts[key]={'judge':valid[0]['judge'],'source':'reused_consistent_existing_judgment','raw_sources':[r['source_result'] for r in valid]}
        elif not items[0].get('prediction') or all(r.get('failure') for r in items):
            verdicts[key]={'judge':{'status':'generation_failure','score':0,'label':'abstained'},'source':'no_committed_diagnosis'}
        else:
            chosen=sorted(items,key=lambda r:(r['prediction'],r['method']))[0]
            jobs.append({'id':key,'case_id':chosen['case_id'],'prediction':chosen['prediction'],'reason':'conflicting_valid_verdicts' if len(scores)>1 else 'no_valid_existing_verdict'})
    base.write_json(out/'source_checksums.json',checksums);base.write_json(out/'jobs.json',jobs)
    base.write_json(out/'original_conflicts.json',conflicts)
    base.write_json(out/'progress.json',{'status':'prepared','completed':0,'expected':len(jobs),'active':{}})
    base.write_json(out/'manifest.json',{'cases':100,'rows':len(rows),'methods':7,'new_adjudications':len(jobs),
        'rule':'One fresh common frozen-prompt verdict for conflicting binary judgments or cases with no valid verdict. Consistent existing valid judgments are reused. No score-dependent retries, no diagnosis regeneration. All source files preserved.',
        'source_data':'Development100 only, no validation cases','judge_sha256':base.sha(out/'snapshot/scripts/medthink_llm_judge.py')})
    judge=base.load_judge(out);judge.GENERATION={**judge.GENERATION,'max_tokens':32768}
    if jobs:
        base.write_json(out/'launch.json',{'pid':os.getpid(),'command':[sys.executable,*sys.argv]})
        policy(out)
        cmd=['python3','/Users/rongcanpei/Documents/ChatGPT/agent-GPU/modality-confidence-experts/integration/restore_after_batch500.py',str(out)]
        watcher=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=(out/'restore.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
        base.write_json(out/'restoration_launch.json',{'pid':watcher.pid,'command':cmd})
        count=0
        def worker(job):
            folder=out/'judgments'/job['id'];folder.mkdir(parents=True,exist_ok=True);case=cases[job['case_id']]
            value=base.judge_answer(folder,{'prediction':job['prediction'],'failure':None,'reference':case['reference']['correct_answer_text']},
                case,{'endpoint':['http://127.0.0.1:18205','http://127.0.0.1:18305'][int(job['id'][:2],16)%2]},judge)
            return job['id'],{'judge':value,'source':'one_common_adjudication','reason':job['reason']}
        with ThreadPoolExecutor(max_workers=24) as pool:
            for f in as_completed([pool.submit(worker,j) for j in jobs]):
                key,value=f.result();verdicts[key]=value;count+=1
                base.write_json(out/'verdicts.json',verdicts)
                base.write_json(out/'progress.json',{'status':'running','completed':count,'expected':len(jobs),'active':{}})
    rescored=[]
    for row in rows:
        verdict=verdicts[row['shared_verdict_id']]
        rescored.append({**row,'raw_judge':row['judge'],'judge':verdict['judge'],'shared_verdict_source':verdict})
    base.write_json(out/'results.json',rescored);base.write_json(out/'verdicts.json',verdicts)
    methods={}
    for row in rescored:methods.setdefault(row['method'],{})[row['case_id']]=row
    summary={name:{'cases':len(v),'correct':sum(r['judge']['score'] for r in v.values()),
        'mean_f1':sum(r['f1'] for r in v.values())/len(v)} for name,v in methods.items()}
    comparisons={name:{baseline:compare(v,methods[baseline]) for baseline in ('direct_vlm','agent_no_confidence')}
                 for name,v in methods.items() if name not in ('direct_vlm','agent_no_confidence')}
    assert all(base.sha(path)==digest for path,digest in checksums.items())
    base.write_json(out/'summary.json',{'methods':summary,'original_conflicting_diagnosis_pairs':len(conflicts),'new_common_judgments':len(jobs),
        'comparisons':comparisons,'all700_source_result_sha256_unchanged':True,
        'interpretation':'Development diagnostics only. Probe decisions are NOT end-to-end Agent trajectories and use extra inference; their comparison to directVLM is a resource-unmatched diagnostic, not proof of confidence-specific benefit. Raw judgments and model outputs retained.'})
    base.write_json(out/'progress.json',{'status':'completed','completed':len(jobs),'expected':len(jobs),'active':{}})
    print(json.dumps({'methods':summary,'conflicts':len(conflicts),'new_adjudications':len(jobs)},ensure_ascii=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--probes',type=Path,nargs=2,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.parent,a.probes,a.out)
