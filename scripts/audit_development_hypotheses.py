"""Judge existing development hypotheses; never regenerate a diagnosis trajectory."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import sys
import threading
import unicodedata

sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base


def normalized(value):return ' '.join(unicodedata.normalize('NFKC',value).lower().split()).strip().rstrip('.')


def prepare(experiment,out):
    experiment,out=Path(experiment).resolve(),Path(out).resolve()
    master=base.read(experiment/'experiment.json')
    if master['partition']!='development':raise ValueError('Hypothesis tuning audits may only use development cases')
    root=experiment/'arms/reliability_agent'
    rows=[base.read(p) for p in root.glob('cases/*/result.json')]
    if len(rows)!=master['case_count']:raise ValueError('Wait for all development diagnosis trajectories; do not select a completion subset')
    out.mkdir(parents=True,exist_ok=False);cases={c['case_id']:c for c in base.read(experiment/'cases.json')}
    reused={}
    for arm in ('reliability_agent','direct_vlm','agent_no_confidence'):
        for path in (experiment/'arms'/arm).glob('cases/*/result.json'):
            row=base.read(path)
            if row.get('prediction') and row['judge']['status']=='judged':
                key=(row['case_id'],normalized(row['prediction']));reused.setdefault(key,[]).append({'judgment':row['judge'],'source':str(path),'source_sha256':base.sha(path)})
    jobs={};states={};sources={}
    for row in rows:
        key=row['case_id'];trace=Path(row['run_dir'])/'trace.jsonl';raw=trace.read_bytes();sources[str(trace)]=hashlib.sha256(raw).hexdigest()
        frames=[]
        for line in raw.decode().splitlines():
            event=json.loads(line)
            if event['kind']!='tool_result' or event.get('name')!='EvidenceAggregator':continue
            response=event.get('metadata',{}).get('response')
            if not response or response.get('status')!='ASSESSMENT_READY':continue
            labels=response['hypothesis_labels'];candidates={}
            for hypothesis,label in labels.items():
                if hypothesis=='__other__':continue
                digest=hashlib.sha256((key+'|'+normalized(label)).encode()).hexdigest()
                jobs.setdefault(digest,{'id':digest,'case_id':key,'candidate':label,'case':cases[key],
                                        'existing_judgments':reused.get((key,normalized(label)),[])})
                candidates[hypothesis]=digest
            frames.append({'aggregation_id':response['aggregation_id'],'labels':labels,'candidate_jobs':candidates,
                'prior':response['prior'],'posterior':response['posterior'],
                'sources':[{k:s.get(k) for k in ('evidence_id','image_sha256','confidence','distribution')} for s in response['projected_sources']],
                'settings':response['settings']})
        states[key]={'frames':frames,'actual_prediction':row.get('prediction'),'actual_judge':row['judge'],'actual_f1':row['f1']}
    base.write_json(out/'jobs.json',list(jobs.values()));base.write_json(out/'states.json',states)
    base.write_json(out/'manifest.json',{'created_at':base.now(),'experiment':str(experiment),'cases':len(rows),'expected_judgments':len(jobs),
        'purpose':'Development-only candidate coverage and scorer diagnosis. New judge calls assess existing proposed labels; no Agent/VLM answers are regenerated.',
        'source_traces_sha256':sources,'jobs_sha256':base.sha(out/'jobs.json'),'states_sha256':base.sha(out/'states.json'),
        'judge_source_sha256':base.sha(experiment/'snapshot/scripts/medthink_llm_judge.py')})
    base.write_json(out/'progress.json',{'status':'prepared','completed':0,'expected':len(jobs)})
    return {'out':str(out),'cases':len(rows),'unique_hypotheses':len(jobs)}


def run(out,workers):
    out=Path(out).resolve();m=base.read(out/'manifest.json');experiment=Path(m['experiment'])
    assert base.sha(out/'jobs.json')==m['jobs_sha256'] and base.sha(out/'states.json')==m['states_sha256']
    judge=base.load_judge(experiment);judge.GENERATION={**judge.GENERATION,'max_tokens':32768}
    jobs=base.read(out/'jobs.json');rows=[];lock=threading.Lock();loads=[0,0]
    def worker(job):
        directory=out/'judgments'/job['id'];directory.mkdir(parents=True,exist_ok=True)
        previous=job['existing_judgments']
        if previous:
            scores={p['judgment']['score'] for p in previous}
            if len(scores)==1:value={**previous[0]['judgment'],'reused_identical_diagnosis':previous}
            else:value={'status':'conflicting_existing_judgments','score':0,'label':'needs_review','sources':previous}
            base.write_json(directory/'judgment.json',value)
        else:
            with lock:
                index=min(range(2),key=lambda i:loads[i]);loads[index]+=1
            try:
                value=base.judge_answer(directory,{'failure':None,'prediction':job['candidate'],'reference':job['case']['reference']['correct_answer_text']},
                    job['case'],{'endpoint':['http://127.0.0.1:18205','http://127.0.0.1:18305'][index]},judge)
            finally:
                with lock:loads[index]-=1
        return {'id':job['id'],'case_id':job['case_id'],'candidate':job['candidate'],'judge':value}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(worker,job) for job in jobs]):
            rows.append(future.result());base.write_json(out/'results.json',rows)
            base.write_json(out/'progress.json',{'status':'running','completed':len(rows),'expected':len(jobs),'updated_at':base.now()})
    base.write_json(out/'progress.json',{'status':'completed','completed':len(rows),'expected':len(jobs),'updated_at':base.now()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);p.add_argument('--experiment',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=32)
    a=p.parse_args()
    if a.action=='prepare':print(json.dumps(prepare(a.experiment,a.out)))
    else:run(a.out,a.workers)
