"""Drain the current worker, then resume unchanged search with more replicas.

The frozen search/metric/Agent sources and original manifest are not modified.
This execution revision changes only request routing and the shared in-flight
limit. Completed answers are verified and reused by the original resume code.
"""
from __future__ import annotations
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import threading
import urllib.request


def now(): return datetime.now(timezone.utc).isoformat()


def read(path): return json.loads(Path(path).read_text())


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def saved_checksums(study):
    result={}
    for path in (study/'run/jobs').glob('*/*/*/*/result.json'):
        value=sha(path)
        if value!=path.with_suffix('.sha256').read_text().strip():
            raise ValueError('Existing result checksum mismatch: '+str(path))
        result[str(path)]=value
    return result


def install_routing(module, endpoints, limit, revision):
    """Override transport construction, without changing any search setting."""
    if len(endpoints)!=len(set(endpoints)) or limit<1:
        raise ValueError('Distinct endpoints and positive capacity required')
    provider,slots,trace=module.Provider,module.ReplicaSlots,module.Trace

    class ExpandedSlots(slots):
        def __init__(self, ignored_endpoints, ignored_limit):
            super().__init__(endpoints,limit)

    class ExpandedProvider(provider):
        def __init__(self, name, config, ignored_endpoints, trace, **kwargs):
            kwargs['max_inflight']=limit
            super().__init__(name,config,endpoints,trace,**kwargs)

    class RevisionTrace(trace):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.emit('execution_routing_revision',revision=str(revision),
                      endpoints=list(endpoints),max_inflight=limit,
                      search_and_generation_settings_unchanged=True)

    module.ReplicaSlots,module.Provider,module.Trace=ExpandedSlots,ExpandedProvider,RevisionTrace


def process_command(pid):
    result=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    return result.stdout.strip()


def ready(endpoints):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in endpoints:
        with opener.open(url.rstrip('/')+'/models',timeout=15) as response:
            if 'Qwen3.5-9B' not in {row['id'] for row in json.load(response)['data']}:
                raise ValueError('Wrong model at '+url)


def worker(study, revision):
    config=read(revision/'revision.json');command=read(study/'command.json')
    entry=Path(command['entry']);execution=entry.parents[1]
    for name,expected in read(study/'execution_checksums.json').items():
        if sha(execution/name)!=expected:raise ValueError('Frozen source changed: '+name)
    for path,expected in read(revision/'preserved_results.json').items():
        if sha(path)!=expected:raise ValueError('Completed answer changed: '+path)
    sys.path.insert(0,str(entry.parent));sys.path.insert(0,str(execution/'src'))
    spec=importlib.util.spec_from_file_location('frozen_search_execution',entry)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    install_routing(module,config['effective_endpoints'],config['effective_max_inflight'],revision)
    return module.main([*command['args'],'--resume','--execute'])


class StagedReplicaSlots:
    """Use auxiliary replicas immediately; add old replicas after their drain."""
    def __init__(self,endpoints,new_endpoints,limit):
        self.endpoints=list(endpoints);self.gate=threading.BoundedSemaphore(limit)
        self.lock=threading.Condition();self.active=[0]*len(endpoints)
        self.total=[0]*len(endpoints);self.counter=0
        self.enabled={i for i,url in enumerate(endpoints) if url in new_endpoints}
        self.per_replica=8

    def include_original(self):
        with self.lock:
            self.enabled=set(range(len(self.endpoints)));self.lock.notify_all()

    @contextmanager
    def reserve(self):
        with self.gate:
            with self.lock:
                self.lock.wait_for(lambda:any(self.active[i]<self.per_replica for i in self.enabled))
                available=[i for i in self.enabled if self.active[i]<self.per_replica]
                index=min(available,key=lambda i:(self.active[i],(i-self.counter)%len(self.active)))
                self.counter+=1;self.active[index]+=1;self.total[index]+=1
            try:yield index
            finally:
                with self.lock:self.active[index]-=1;self.lock.notify_all()

    def snapshot(self):
        with self.lock:
            return {url:{'active':self.active[i],'requests':self.total[i],'enabled':i in self.enabled}
                    for i,url in enumerate(self.endpoints)}


def coordinate(study,revision):
    config=read(revision/'revision.json');command=read(study/'command.json')
    # Stop dispatch is acknowledged before claiming any work. In-flight old
    # jobs are explicitly excluded, so two schedulers never generate one job.
    while True:
        progress=read(study/'run/progress.json')
        if progress.get('stopping'):break
        if process_command(config['old_orchestrator_pid'])!=config['old_orchestrator_command']:
            raise RuntimeError('Old writer exited before drain acknowledgement; inspect saved jobs')
        time.sleep(1)
    def key(job):return tuple(job[k] for k in ('metric','depth','case_id','repeat'))
    old_active={key(job) for job in progress['active']}
    save(revision/'old_inflight_jobs.json',progress['active'])
    ready(config['effective_endpoints'])
    hook=config.get('before_resume_hook')
    if hook:subprocess.run([command['python'],hook,'--study',str(study)],check=True)
    entry=Path(command['entry']);execution=entry.parents[1]
    for name,expected in read(study/'execution_checksums.json').items():
        if sha(execution/name)!=expected:raise ValueError('Frozen source changed: '+name)
    sys.path.insert(0,str(entry.parent));sys.path.insert(0,str(execution/'src'))
    spec=importlib.util.spec_from_file_location('frozen_parallel_search',entry)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    plan=read(study/'run/manifest.json')['plan'];rows={r['id']:r for r in read(Path(plan['input_experiment'])/'inputs/cases.json')}
    module.configure_proxy(plan['tool_proxy'])
    install_routing(module,config['effective_endpoints'],config['effective_max_inflight'],revision)
    pool=StagedReplicaSlots(config['effective_endpoints'],config['new_endpoints'],config['effective_max_inflight'])
    embeddings=module.EmbeddingCache(plan['embed_url']);root=study/'run'
    def published(job):
        # Only the atomic public result is visible to this polling scheduler.
        # An attempt file may be between result and checksum publication.
        path=module.job_folder(root,job)/'result.json'
        return module.saved_job(root,job) if path.exists() else None
    pending=[job for job in plan['jobs'] if key(job) not in old_active and published(job) is None]
    configurations=list(dict.fromkeys((j['metric'],j['depth']) for j in plan['jobs']))
    pending.sort(key=lambda j:(j['repeat'],
        (configurations.index((j['metric'],j['depth']))-plan['case_ids'].index(j['case_id']))%len(configurations),
        plan['case_ids'].index(j['case_id'])))
    save(revision/'claimed_jobs.json',pending)
    save(study/'active_execution.json',{'revision':str(revision),'worker_pid':os.getpid(),
         'old_worker_pid':config['old_worker_pid'],'effective_endpoints':config['effective_endpoints'],
         'max_inflight':config['effective_max_inflight'],'new_jobs_exclude_old_inflight':True,'started_at':now()})
    stopped=threading.Event()
    def stop(signum,frame):stopped.set()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    futures={};offset=0;owns_main_writer=False;main_lock=(root/'runner.lock').open('a')
    import fcntl
    with ThreadPoolExecutor(max_workers=plan['workers']) as executor:
        while futures or (offset<len(pending) and not stopped.is_set()) or not owns_main_writer:
            if not owns_main_writer and process_command(config['old_orchestrator_pid'])!=config['old_orchestrator_command']:
                fcntl.flock(main_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                current=saved_checksums(study)
                for path,value in read(revision/'preserved_results.json').items():
                    if current.get(path)!=value:raise ValueError('Completed answer changed during transition')
                for job in progress['active']:
                    if published(job) is None:raise ValueError('Old in-flight job did not finish; review before recovery')
                save(revision/'after_drain_checksums.json',current)
                owns_main_writer=True;pool.include_original()
            while len(futures)<plan['workers'] and offset<len(pending) and not stopped.is_set():
                job=pending[offset];offset+=1
                futures[executor.submit(module.run_job,root,job,plan,rows[job['case_id']],pool,embeddings)]=job
            done,_=wait(futures,timeout=5,return_when=FIRST_COMPLETED) if futures else (set(),set())
            if not futures and not owns_main_writer:time.sleep(5)
            for future in done:
                job=futures.pop(future);result=future.result()
                print(json.dumps({**job,'stop':result['stop'],'f1':result['f1']}),flush=True)
            all_results=[r for job in plan['jobs'] if (r:=published(job)) is not None]
            state={'updated_at':now(),'completed':len(all_results),'expected':450,'active':list(futures.values()),
                   'replicas':pool.snapshot(),'stopping':stopped.is_set(),'original_worker_drained':owns_main_writer}
            save(revision/'progress.json',state)
            if owns_main_writer:
                save(root/'progress.json',state);save(root/'results.json',all_results)
                save(root/'summary.json',module.summarize(plan,all_results))
                save(study/'pipeline_status.json',{'stage':'experiment','revision':str(revision),'worker_pid':os.getpid(),'expected_jobs':450})
    main_lock.close()
    if len(all_results)!=450:
        save(study/'pipeline_status.json',{'stage':'experiment_stopped','revision':str(revision),'completed':len(all_results)});return
    save(study/'pipeline_status.json',{'stage':'analysis','revision':str(revision)})
    with (study/'analysis.log').open('ab',buffering=0) as log:
        code=subprocess.call([command['python'],str(study/'analysis_source.py'),'--study',str(study)],stdout=log,stderr=subprocess.STDOUT)
    restore=[]
    for name in ('restore_idle_gpu.py','restore_idle_gpu_a800.py'):
        if (study/name).exists():
            with (study/'gpu_restore.log').open('ab',buffering=0) as log:
                restore.append(subprocess.call([command['python'],str(study/name),'--study',str(study)],stdout=log,stderr=subprocess.STDOUT))
    save(study/'pipeline_status.json',{'stage':'completed' if code==0 else 'analysis_failed',
         'revision':str(revision),'analysis_returncode':code,'gpu_restore_returncodes':restore,'finished_at':now()})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('study',type=Path)
    parser.add_argument('--new-endpoints',nargs='+');parser.add_argument('--max-inflight',type=int,default=64)
    parser.add_argument('--before-resume-hook',type=Path)
    parser.add_argument('--revision',type=Path);parser.add_argument('--coordinate',action='store_true')
    parser.add_argument('--worker',action='store_true');args=parser.parse_args();study=args.study.resolve()
    if args.worker:return worker(study,args.revision)
    if args.coordinate:return coordinate(study,args.revision)
    if not args.new_endpoints:raise ValueError('New endpoints required')
    old=read(study/'launch.json');status=read(study/'pipeline_status.json')
    if status.get('stage')!='experiment' or status.get('worker_pid') is None:
        raise ValueError('Expected the original experiment worker')
    endpoints=read(study/'run/manifest.json')['plan']['base_urls']+args.new_endpoints
    ready(endpoints)
    old_command=process_command(old['orchestrator_pid']);worker_command=process_command(status['worker_pid'])
    if str(study/'orchestrator.py') not in old_command or str(study/'execution/search-depth/run_metrics_v2.py') not in worker_command:
        raise ValueError('Original process identity mismatch; no signal sent')
    revision=study/'execution_revisions'/('a800_pool_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    revision.mkdir(parents=True,exist_ok=False)
    (revision/'runner.py').write_bytes(Path(__file__).read_bytes())
    (revision/'runner.sha256').write_text(sha(revision/'runner.py')+'\n')
    save(revision/'preserved_results.json',saved_checksums(study))
    save(revision/'revision.json',{'created_at':now(),'authorization':'User supplied SSH 52179 and requested four new replicas to share experiment load.',
        'effective_endpoints':endpoints,'effective_max_inflight':args.max_inflight,
        'new_endpoints':args.new_endpoints,'before_resume_hook':str(args.before_resume_hook.resolve()) if args.before_resume_hook else None,
        'original_plan_unchanged':True,'changes':['transport replica pool','global in-flight request capacity'],
        'old_worker_pid':status['worker_pid'],'old_orchestrator_pid':old['orchestrator_pid'],
        'old_orchestrator_command':old_command,'new_hardware':'8x A800 80GB; 4 replicas x TP2; original H20 replicas TP1 retained'})
    command=read(study/'command.json')
    # Preserve authentication in process environment; never copy secret values
    # into the revision, request artifacts, or logs.
    project=Path(command['python']).parents[2]
    for line in (project/'.env').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            key,value=line.split('=',1)
            os.environ.setdefault(key.strip(),value.strip().strip('\"\''))
    with (revision/'coordinator.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([command['python'],str(revision/'runner.py'),str(study),
             '--coordinate','--revision',str(revision)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    caffeine=subprocess.Popen(['/usr/bin/caffeinate','-dimsu','-w',str(child.pid)],stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    save(revision/'launch.json',{'coordinator_pid':child.pid,'caffeinate_pid':caffeine.pid,'time':now()})
    os.kill(status['worker_pid'],signal.SIGTERM)
    print(json.dumps({'revision':str(revision),'coordinator_pid':child.pid,'stage':'draining_current_trajectories'}))


if __name__=='__main__':raise SystemExit(main())
