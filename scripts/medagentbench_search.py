#!/usr/bin/env python3
"""Prepare or resume an isolated Task9 three-metric block-search experiment.

Preparing only reads FHIR and freezes source. --execute on the saved runner starts
actual GPU work, first releasing occupancy. No changes to the running Web server.
"""
from __future__ import annotations
import argparse
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import asdict
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import urllib.request
from zoneinfo import ZoneInfo

HERE=Path(__file__).absolute()
SAVED=HERE.name=='runner.py' and (HERE.parent/'plan.json').exists()
CODE=HERE.parent/'snapshot' if SAVED else HERE.parents[1]
sys.path.insert(0,str(CODE/'src'))
sys.path.insert(0,str(CODE/'search-depth'))
from ama.web_medagentbench import FHIR,MedAgentBenchLab
from ama.web_replicas import WebReplicas
from ama.web_gpu import handoff
from run_metrics_v2 import Trace,Provider,save,read,digest,now
from block_search_v2 import SearchConfig,search
from medagentbench_search import BenchEnvironment,OfficialEvaluator,PlanAssessment,PLAN_PROMPT,EVIDENCE_PROMPT,PLAN_PROTOCOL_VERSION

METRICS=['answer_concentration','evidence_sufficiency','oracle_similarity']
DEFINITIONS={'answer_concentration':'task_plan_consistency_v1',
 'evidence_sufficiency':'task_plan_evidence_sufficiency_v1',
 'oracle_similarity':'official_task_pass_probability_v1'}
FILES=['scripts/medagentbench_search.py','scripts/connect_aistudio.sh',
 'src/ama/__init__.py','src/ama/model.py','src/ama/web_gpu.py','src/ama/web_replicas.py','src/ama/web_medagentbench.py',
 'search-depth/block_search_v2.py','search-depth/metrics_v2.py','search-depth/run_metrics_v2.py',
 'search-depth/semantic_metric_v2.py','search-depth/oracle_metric_v2.py','search-depth/medagentbench_search.py',
 'local_data/medagentbench/SOURCE.json','local_data/medagentbench/refsol.py','local_data/medagentbench/funcs_v1.json',
 'local_data/medagentbench/test_data_v2.json','local_data/medagentbench/upstream_executor.py','local_data/medagentbench/LICENSE',
 'tests/test_medagentbench_search.py','tests/test_search_metrics_v2.py','tests/test_search_semantic_metric.py','ama.json']


def prepare(args):
    repo=CODE
    root=args.output.absolute() if args.output else repo/'runs/experiments'/('medagentbench_task9_search_'+datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True,exist_ok=False)
    settings=read(repo/'ama.json')
    settings['web_pool']['max_inflight']=args.max_inflight
    settings['web_pool']['per_endpoint']=args.per_endpoint
    assert len(settings['web_pool']['replicas'])==4
    assert {r['base_url'] for r in settings['web_pool']['replicas']}=={f'http://127.0.0.1:{p}/v1' for p in range(8000,8004)}
    for name in FILES:
        target=root/'snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/name,target)
    shutil.copy2(HERE,root/'runner.py')
    baseline=repo/'runs/experiments/medagentbench_task9_plain30_20261026_154536'
    baseline_summary=read(baseline/'final_summary.json')
    assert baseline_summary['completed_cases']==30
    (root/'prepared_ui').mkdir(exist_ok=True)
    lab=MedAgentBenchLab(SimpleNamespace(config_path=repo/'ama.json',runs_root=root/'prepared_ui'))
    assert lab.health(True)['ready']
    ids=[f'task9_{i}' for i in range(1,31)]
    jobs=[{'case_id':case,'metric':metric,'depth':depth,'repeat':1}
          for case in ids for depth in args.depths for metric in METRICS]
    inputs={c:{'case':lab.cases[c],'history':[{'role':'user','content':lab.prompt(lab.cases[c])}]} for c in ids}
    prior={row['case_id']:row for row in read(baseline/'final_results.json')['results']}
    assert all(inputs[c]['history'][0] == prior[c]['messages'][0] for c in ids), 'Actor prompt differs from baseline'
    save(root/'inputs/cases.json',inputs)
    def reference(case_id):
        case=lab.cases[case_id]
        result=lab.fhir.get(f"Observation?patient={case['eval_MRN']}&code=K&_count=5000&_format=json")
        assert result['ok'],result.get('error')
        save(root/f'evaluator/reference/{case_id}.json',result)
        return case_id
    with ThreadPoolExecutor(max_workers=4) as executor:list(executor.map(reference,ids))
    plan={'created_at':now(),'runtime_repo':str(repo),'root':str(root),'case_ids':ids,'jobs':jobs,
          'model_alias':'qwen35-pool','model_config':settings['models']['qwen35'],
          'web_pool':settings['web_pool'],'workers':args.workers,'max_steps':8,'candidates':8,'eval_samples':8,
          'branch_workers':8,'eval_workers':8,'rollouts':1,'max_calls':2000,'request_timeout':600,
          'metric_definitions':DEFINITIONS,'plan_protocol':PLAN_PROTOCOL_VERSION,
          'fhir_base':lab.fhir.base,'baseline':str(baseline),'baseline_success_rate':baseline_summary['final_success_rate'],
          'baseline_summary_sha256':digest(baseline/'final_summary.json'),
          'actor_prompt':'Pinned official prompt, byte-identical to the prior Task9 plain baseline',
          'probe_prompts':{'plan':PLAN_PROMPT,'evidence':EVIDENCE_PROMPT},
          'terminal_scoring':{'answer_concentration':'Independent plan samples from before actual FINISH; support for actual executed plan',
                              'evidence_sufficiency':'Independent self-reported whole-plan evidence support, excluding actual FINISH',
                              'oracle_similarity':'Grade actual terminal history and FINISH once, no replacement answer'},
          'oracle_nonterminal':'8 hypothetical complete plans, including remaining POSTs, graded privately by unchanged official rules within total 8-round budget',
          'note':'Metric IDs are compatibility keys. This task-plan consistency is structured, not diagnosis embedding similarity. Hypothetical plan actions never enter the acting Agent history.'}
    save(root/'plan.json',plan)
    files={str(p.relative_to(root)):digest(p) for p in (root/'snapshot').rglob('*') if p.is_file()}
    files.update({str(p.relative_to(root)):digest(p) for p in (root/'evaluator').rglob('*.json')})
    files.update({'inputs/cases.json':digest(root/'inputs/cases.json'),'plan.json':digest(root/'plan.json'),
                  'runner.py':digest(root/'runner.py')})
    save(root/'manifest.json',{'created_at':now(),'files_sha256':files,'configuration':plan,
                               'baseline_files_untouched':True,'new_task_trajectories':len(jobs)})
    save(root/'summary.json',{'status':'prepared','completed':0,'expected':len(jobs),'groups':{}})
    (repo/'runs/experiments/medagentbench_search_latest.txt').write_text(str(root)+'\n')
    print(json.dumps({'root':str(root),'jobs':len(jobs),'workers':args.workers,
                      'max_inflight':args.max_inflight,'per_endpoint':args.per_endpoint}),flush=True)
    return root


class JobTrace(Trace):
    def __init__(self,root):
        super().__init__(root);self.stats_lock=threading.Lock();self.counts=Counter();self.endpoints=Counter()
    def emit(self,kind,**fields):
        super().emit(kind,**fields)
        with self.stats_lock:
            self.counts[kind]+=1
            if kind=='metric_sample':
                self.counts['invalid_plan_samples']+=bool(fields['plan']['error'])
            if kind=='tool_result':self.counts['tool_errors']+=not fields.get('ok',False)
            if kind=='model_request':self.endpoints[fields['endpoint']]+=1
    def snapshot(self):
        with self.stats_lock:return {'events':dict(self.counts),'endpoints':dict(self.endpoints)}


class BatchPool(WebReplicas):
    def __init__(self,repo,config,stopped):
        super().__init__(repo,config);self.stopped=stopped;self.peak=0
    def reserve(self,cancel=None):
        parent=super().reserve(cancel=self.stopped)
        from contextlib import contextmanager
        @contextmanager
        def slot():
            with parent as index:
                with self.condition:self.peak=max(self.peak,sum(self.active))
                yield index
        return slot()


def job_key(job):return f"{job['metric']}/depth-{job['depth']}/{job['case_id']}/repeat-01"


def summarize(plan,completed,*,status,active=None,pool=None):
    groups={}
    for metric in METRICS:
        for depth in sorted({j['depth'] for j in plan['jobs']}):
            rows=[r for r in completed if r['metric']==metric and r['depth']==depth]
            n=len(rows);passed=sum(r['official_success'] is True for r in rows)
            groups[f'{metric}/depth-{depth}']={'metric_definition':DEFINITIONS[metric],
                'depth':depth,'completed':n,'expected':30,'passed':passed,
                'success_rate_completed':passed/n if n else None,'final_success_rate':passed/30 if n==30 else None,
                'stops':dict(Counter(r['stop'] for r in rows)),
                'grading_errors':sum(r['grade_status']=='grading_error' for r in rows),
                'model_requests':sum(r['model_requests'] for r in rows),
                'avg_model_requests':sum(r['model_requests'] for r in rows)/n if n else None,
                'probe_samples':sum(r['probe_samples'] for r in rows),
                'invalid_plan_samples':sum(r['invalid_plan_samples'] for r in rows),
                'tool_errors':sum(r['tool_errors'] for r in rows)}
    return {'updated_at':now(),'status':status,'completed':len(completed),'expected':len(plan['jobs']),
            'passed':sum(r['official_success'] is True for r in completed),'groups':groups,
            'baseline':{'cases':30,'success_rate':plan['baseline_success_rate'],'path':plan['baseline']},
            'active':active or [],'replicas':pool.snapshot() if pool else None,
            'peak_inflight':pool.peak if pool else 0,
            'comparison_note':'One trajectory per case per group, extra search compute; not a matched-compute baseline.'}


def execute(root):
    root=Path(root).absolute();plan=read(root/'plan.json');manifest=read(root/'manifest.json')
    for name,sha in manifest['files_sha256'].items():
        if digest(root/name)!=sha:raise ValueError('Frozen input/source changed: '+name)
    lock=(root/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    inputs=read(root/'inputs/cases.json');stopped=threading.Event()
    def stop(*_):stopped.set()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    os.environ.setdefault('AISTUDIO_API_KEY','local')
    pool=BatchPool(Path(plan['runtime_repo']),plan['web_pool'],stopped)
    print(json.dumps({'phase':'preparing_gpu','pid':os.getpid(),'jobs':len(plan['jobs'])}),flush=True)
    prep=pool.begin('medagentbench-task9-search-experiment');save(root/'gpu_preparation.json',prep)
    evaluators={c:OfficialEvaluator(row['case'],root/'snapshot/local_data/medagentbench/refsol.py',
                    plan['fhir_base'],read(root/f'evaluator/reference/{c}.json')) for c,row in inputs.items()}
    completed=[];pending=[]
    for job in plan['jobs']:
        result_file=root/'jobs'/job_key(job)/'summary.json'
        if result_file.exists():completed.append(read(result_file))
        else:pending.append(job)
    acquired=True
    started=time.monotonic()
    save(root/'execution.json',{'pid':os.getpid(),'started_at':now(),'workers':plan['workers'],
                              'max_inflight':pool.limit,'per_endpoint':pool.per_endpoint})
    def run_job(job):
        target=root/'jobs'/job_key(job);target.mkdir(parents=True,exist_ok=True)
        if (target/'trace.jsonl').exists():
            raise ValueError('Partial job exists; preserving it instead of silently resampling: '+str(target))
        trace=JobTrace(target)
        provider=Provider(plan['model_alias'],plan['model_config'],pool.endpoints,trace,pool=pool,
                          max_inflight=pool.limit,max_calls=plan['max_calls'],timeout=plan['request_timeout'],retries=2)
        provider.cancel=stopped
        cfg=SearchConfig(metric=job['metric'],depth=job['depth'],candidates=plan['candidates'],
            rollouts=1,eval_samples=plan['eval_samples'],max_steps=plan['max_steps'],branch_workers=8,eval_workers=8)
        save(target/'input.json',{'job':job,'search_config':asdict(cfg),'messages':inputs[job['case_id']]['history'],
            'metric_definition':DEFINITIONS[job['metric']],'model_config':plan['model_config'],
            'evaluator_reference_sha256':evaluators[job['case_id']].reference_digest})
        env=BenchEnvironment(provider,FHIR(plan['fhir_base']),inputs[job['case_id']]['history'],
                             evaluator=evaluators[job['case_id']])
        began=time.monotonic();result=search(env,cfg,assess_fn=PlanAssessment())
        if result['stop']=='final_answer':
            grade=evaluators[job['case_id']].grade(result['history'],result['prediction'][7:-1],max_rounds=8)
        else:grade={'status':'not_finished','success':False}
        # A separate offline artifact retains every committed action, all checkpoint
        # alternatives, plan samples, and paths to raw requests/reasoning/tool results.
        save(target/'result.json',{'job':job,'result':result,'official_grade':grade,'provider_usage':dict(provider.usage),
                                  'provider_calls':provider.calls,'duration_seconds':time.monotonic()-began,
                                  'trace_path':str(target/'trace.jsonl')})
        stats=trace.snapshot();c=stats['events']
        row={**job,'metric_definition':DEFINITIONS[job['metric']],'official_success':grade['success'],
             'grade_status':grade['status'],'stop':result['stop'],'steps':result['steps'],
             'model_requests':provider.calls,'probe_samples':c.get('metric_sample',0),
             'invalid_plan_samples':c.get('invalid_plan_samples',0),'tool_errors':c.get('tool_errors',0),
             'duration_seconds':time.monotonic()-began,'result_path':str(target/'result.json'),
             'trace_path':str(target/'trace.jsonl'),'result_sha256':digest(target/'result.json'),
             'trace_sha256':digest(target/'trace.jsonl'),'tokens':dict(provider.usage),'endpoints':stats['endpoints']}
        save(target/'summary.json',row)
        print(json.dumps({'phase':'job_completed','case':job['case_id'],'metric':job['metric'],
                          'depth':job['depth'],'success':grade['success'],'stop':result['stop'],
                          'requests':provider.calls,'seconds':round(row['duration_seconds'],1)}),flush=True)
        return row
    def write(status,futures):
        save(root/'results.json',{'results':sorted(completed,key=lambda r:(r['metric'],r['depth'],int(r['case_id'].split('_')[1])))})
        active=[job for job in futures.values()]
        summary=summarize(plan,completed,status=status,active=active,pool=pool)
        summary['elapsed_seconds']=time.monotonic()-started
        save(root/'summary.json',summary);save(root/'progress.json',summary)
    fatal=None
    try:
        # The first case/depth1 in each metric is the live protocol pilot. The
        # generated trajectories are retained and count in the full experiment.
        pilot=[j for j in pending if j['case_id']=='task9_1' and j['depth']==1]
        stages=[pilot,[j for j in pending if j not in pilot]]
        with ThreadPoolExecutor(max_workers=plan['workers']) as executor:
            for stage_index,jobs in enumerate(stages):
                iterator=iter(jobs);futures={}
                while True:
                    while not stopped.is_set() and len(futures)<plan['workers']:
                        try:job=next(iterator)
                        except StopIteration:break
                        futures[executor.submit(run_job,job)]=job
                    write('stopping' if stopped.is_set() else ('pilot' if stage_index==0 else 'running'),futures)
                    if not futures:break
                    done,_=wait(futures,timeout=5,return_when=FIRST_COMPLETED)
                    for future in done:
                        job=futures.pop(future)
                        try:completed.append(future.result())
                        except Exception as exc:
                            fatal=f'{type(exc).__name__}: {exc}';stopped.set()
                            save(root/'execution_error.json',{'job':job,'error':fatal,'time':now()})
                if stopped.is_set():break
                if stage_index==0 and pilot:
                    pilot_rows=[r for r in completed if r['case_id']=='task9_1' and r['depth']==1]
                    samples=sum(r['probe_samples'] for r in pilot_rows)
                    invalid=sum(r['invalid_plan_samples'] for r in pilot_rows)
                    passed=bool(samples and invalid<samples and all(r['grade_status']!='grading_error' for r in pilot_rows))
                    save(root/'pilot_validation.json',{'passed':passed,'samples':samples,'invalid':invalid,
                                'jobs':pilot_rows,'trajectories_reused_in_full_experiment':True})
                    if not passed:
                        fatal='Live plan protocol pilot failed; no full batch dispatched';stopped.set();break
    finally:
        status='completed' if len(completed)==len(plan['jobs']) else 'failed' if fatal else 'stopped'
        write(status,{})
        if acquired:save(root/'pool_end.json',pool.end('medagentbench-task9-search-experiment'))
        # The one-shot parent supervisor checks Web/worker idleness after this
        # process exits, then restores occupancy if it is safe to do so.
        save(root/'finished.json',{'status':status,'completed':len(completed),'finished_at':now(),'error':fatal})
        for name in ('final_results.json','final_summary.json'):
            assert digest(Path(plan['baseline'])/name)==read(root/'baseline_checksums.json')[name]
        print(json.dumps({'phase':status,'completed':len(completed),'expected':len(plan['jobs'])}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--max-inflight',type=int,default=32)
    parser.add_argument('--per-endpoint',type=int,default=8)
    parser.add_argument('--depths',type=int,nargs='+',default=[1,2,3])
    args=parser.parse_args()
    if SAVED:
        if not args.execute:raise ValueError('Saved runner requires --execute')
        execute(HERE.parent)
    else:
        if args.execute:raise ValueError('Prepare a frozen runner before executing it')
        assert 1<=args.workers<=16 and 1<=args.max_inflight<=64 and 1<=args.per_endpoint<=16
        assert set(args.depths)<={1,2,3} and len(set(args.depths))==len(args.depths)
        root=prepare(args)
        baseline=Path(read(root/'plan.json')['baseline'])
        save(root/'baseline_checksums.json',{name:digest(baseline/name) for name in ('final_results.json','final_summary.json')})

if __name__=='__main__':main()
