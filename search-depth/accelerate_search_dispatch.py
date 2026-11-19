"""Increase scheduling capacity while preserving frozen model/search semantics.

Legacy dispatchers drain explicitly excluded jobs. New requests use unique
physical replicas, configurable per-replica limits, and availability gating.
No successful or completed failed answer is resampled.
"""
from __future__ import annotations
import argparse
from concurrent.futures import FIRST_COMPLETED,ThreadPoolExecutor,wait
from contextlib import contextmanager
from datetime import datetime,timezone
import fcntl,hashlib,importlib.util,json,os,signal,subprocess,sys,threading,time
from pathlib import Path
import urllib.request


def now():return datetime.now(timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(job):return tuple(job[k] for k in ('metric','depth','case_id','repeat'))
def save(path,value):
    path=Path(path);tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)
def command(pid):return subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True).stdout.strip()
def alive(actor):return command(actor['pid'])==actor['command']


def partition_pending(jobs,excluded,published):
    if len({key(j) for j in jobs})!=len(jobs):raise ValueError('Duplicate experiment job')
    return [j for j in jobs if key(j) not in excluded and not published(j)]


def legacy_barrier_allows_dispatch(offset,total,living,enabled):
    # Keep one unstarted job until the previous writer exits. This prevents
    # its completion hooks from racing the new writer's final analysis.
    return not (enabled and living and offset>=total-1)


class AvailableReplicaPool:
    def __init__(self,entries):
        urls=[e['url'] for e in entries];physical=[e['physical_id'] for e in entries if e['enabled']]
        if len(set(urls))!=len(urls) or len(set(physical))!=len(physical):raise ValueError('Duplicate physical replica or endpoint')
        if any(e['capacity']<1 for e in entries):raise ValueError('Positive capacity required')
        self.endpoints=urls;self.entries=entries;self.active=[0]*len(entries);self.total=[0]*len(entries)
        self.healthy=[False]*len(entries);self.reserved=[0]*len(entries);self.reason=['not_checked']*len(entries)
        self.lock=threading.Condition();self.counter=0

    def update(self,entries,reservations):
        if [e['url'] for e in entries]!=self.endpoints:raise ValueError('Endpoint URLs are fixed for this execution; update the SSH forwarding instead')
        physical=[e['physical_id'] for e in entries if e['enabled']]
        if len(physical)!=len(set(physical)):raise ValueError('Aliased ports must not count as separate physical replicas')
        with self.lock:
            self.entries=entries
            self.reserved=[reservations.get(e['physical_id'],0) for e in entries]
            self.lock.notify_all()

    def health(self,index,healthy,reason):
        with self.lock:
            self.healthy[index]=healthy;self.reason[index]=reason;self.lock.notify_all()

    def failure(self,url,error):
        if url in self.endpoints:self.health(self.endpoints.index(url),False,str(error))

    @contextmanager
    def reserve(self):
        with self.lock:
            def available():
                return [i for i,e in enumerate(self.entries) if e['enabled'] and self.healthy[i]
                        and self.active[i]<max(0,e['capacity']-self.reserved[i])]
            self.lock.wait_for(lambda:bool(available()))
            index=min(available(),key=lambda i:(self.active[i]+self.reserved[i],(i-self.counter)%len(self.entries)))
            self.counter+=1;self.active[index]+=1;self.total[index]+=1
        try:yield index
        finally:
            with self.lock:self.active[index]-=1;self.lock.notify_all()

    def snapshot(self):
        with self.lock:
            return {e['url']:{'physical_id':e['physical_id'],'enabled':e['enabled'],'healthy':self.healthy[i],
                 'capacity':e['capacity'],'legacy_reserved':self.reserved[i],'active':self.active[i],
                 'requests':self.total[i],'health':self.reason[i]} for i,e in enumerate(self.entries)}


def load_runtime(study):
    cmd=read(study/'command.json');entry=Path(cmd['entry']);execution=entry.parents[1]
    for name,expected in read(study/'execution_checksums.json').items():
        if sha(execution/name)!=expected:raise ValueError('Frozen source changed: '+name)
    sys.path.insert(0,str(entry.parent));sys.path.insert(0,str(execution/'src'))
    spec=importlib.util.spec_from_file_location('frozen_accelerated_search',entry)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module


def install_transport(module,pool,revision):
    original_provider,original_model,original_trace=module.Provider,module.Model,module.Trace
    class GatedModel(original_model):
        def __init__(self,name,config,*args,**kwargs):
            self.transport_url=config['base_url'];super().__init__(name,config,*args,**kwargs)
        def complete(self,*args,**kwargs):
            try:return super().complete(*args,**kwargs)
            except module.ModelError as exc:
                if 'model connection failed:' in str(exc) or exc.http_status in (408,429,500,502,503,504):
                    pool.failure(self.transport_url,exc)
                raise
    class SharedProvider(original_provider):
        def __init__(self,name,config,ignored_endpoints,trace,**kwargs):
            kwargs['pool']=pool;kwargs['max_inflight']=sum(e['capacity'] for e in pool.entries)
            super().__init__(name,config,pool.endpoints,trace,**kwargs)
    class RevisionTrace(original_trace):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.emit('execution_routing_revision',revision=str(revision),endpoints=pool.endpoints,
                      capacities='runtime_control.json',search_and_generation_settings_unchanged=True)
    module.Model,module.Provider,module.Trace=GatedModel,SharedProvider,RevisionTrace


def probe(url):
    try:
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url.rstrip('/')+'/models',timeout=4) as response:
            assert 'Qwen3.5-9B' in {r['id'] for r in json.load(response)['data']}
        return True,'ready'
    except Exception as exc:return False,type(exc).__name__+': '+str(exc)


def execute(study,revision):
    setup=read(revision/'revision.json');actors=setup['legacy_actors'];module=load_runtime(study)
    root=study/'run';plan=read(root/'manifest.json')['plan'];rows={x['id']:x for x in read(Path(plan['input_experiment'])/'inputs/cases.json')}
    control=read(revision/'runtime_control.json');pool=AvailableReplicaPool(control['endpoints'])
    module.configure_proxy(plan['tool_proxy']);install_transport(module,pool,revision)
    embeddings=module.EmbeddingCache(plan['embed_url']);excluded={key(j) for j in setup['excluded_inflight']}
    def published(job):
        path=module.job_folder(root,job)/'result.json'
        return module.saved_job(root,job) if path.exists() else None
    pending=partition_pending(plan['jobs'],excluded,lambda j:published(j) is not None)
    groups=list(dict.fromkeys((j['metric'],j['depth']) for j in plan['jobs']))
    pending.sort(key=lambda j:(j['repeat'],(groups.index((j['metric'],j['depth']))-plan['case_ids'].index(j['case_id']))%len(groups),plan['case_ids'].index(j['case_id'])))
    save(revision/'claimed_jobs.json',pending)
    if len({key(j) for j in pending})!=len(pending):raise ValueError('Duplicate claimed job')
    if {key(j) for j in pending}&excluded:raise ValueError('Legacy claim overlap')
    stopped=threading.Event();health_stopped=threading.Event()
    def health_loop():
        while not health_stopped.is_set():
            config=read(revision/'runtime_control.json')
            with ThreadPoolExecutor(max_workers=len(config['endpoints'])) as executor:
                futures={executor.submit(probe,e['url']):i for i,e in enumerate(config['endpoints']) if e['enabled']}
                for f,i in futures.items():
                    good,reason=f.result();pool.health(i,good,reason)
            health_stopped.wait(10)
    thread=threading.Thread(target=health_loop,daemon=True);thread.start()
    signal.signal(signal.SIGTERM,lambda *_:stopped.set());signal.signal(signal.SIGINT,lambda *_:stopped.set())
    save(study/'active_execution.json',{'revision':str(revision),'worker_pid':os.getpid(),'workers':control['workers'],
         'max_inflight_if_all_replicas_available':sum(e['capacity'] for e in control['endpoints']),
         'resource_mode':control.get('resource_mode'),'legacy_actors':actors,'started_at':now()})
    writer=False;lock=(root/'runner.lock').open('a');futures={};offset=0
    with ThreadPoolExecutor(max_workers=32) as executor:
        while futures or (offset<len(pending) and not stopped.is_set()) or not writer:
            living=[a for a in actors if alive(a)]
            reservations={};legacy_jobs=[]
            for actor in living:
                state=read(actor['progress_path'])
                legacy_jobs.extend(state['active'])
                for url,replica in state['replicas'].items():
                    physical=setup['endpoint_to_physical'].get(url)
                    if physical:reservations[physical]=reservations.get(physical,0)+replica.get('active',0)
            control=read(revision/'runtime_control.json')
            if living and setup.get('exclusive_old_replicas_until_legacy_exit',False):
                legacy_urls={url for actor in living for url in read(actor['progress_path'])['replicas']}
                reservations={e['physical_id']:e['capacity'] for e in control['endpoints'] if e['url'] in legacy_urls}
            pool.update(control['endpoints'],reservations)
            if not living and not writer:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                for path,expected in read(revision/'preserved_results.json').items():
                    if sha(path)!=expected:raise ValueError('Existing result changed: '+path)
                if any(published(j) is None for j in setup['excluded_inflight']):
                    raise ValueError('A legacy in-flight result is missing; preserve state and review')
                writer=True;save(revision/'legacy_drained.json',{'time':now()})
            available=any(e['enabled'] and e['healthy'] for e in pool.snapshot().values())
            while available and len(futures)<control['workers'] and offset<len(pending) and not stopped.is_set():
                if not legacy_barrier_allows_dispatch(offset,len(pending),living,setup.get('withhold_final_job_until_legacy_exit',False)):break
                job=pending[offset];offset+=1
                futures[executor.submit(module.run_job,root,job,plan,rows[job['case_id']],pool,embeddings)]=job
            done,_=wait(futures,timeout=5,return_when=FIRST_COMPLETED) if futures else (set(),set())
            if not futures:time.sleep(2)
            for f in done:
                job=futures.pop(f);result=f.result()
                print(json.dumps({**job,'stop':result['stop'],'f1':result['f1']}),flush=True)
            results=[r for j in plan['jobs'] if (r:=published(j)) is not None]
            state={'updated_at':now(),'completed':len(results),'expected':450,'active':list(futures.values()),
                   'replicas':pool.snapshot(),'workers':control['workers'],'stopping':stopped.is_set(),
                   'legacy_running':[a['pid'] for a in living],'owns_main_writer':writer,
                   'legacy_active':legacy_jobs,'total_active_trajectories':len(futures)+len(legacy_jobs),
                   'effective_capacity':sum(e['capacity'] for e in control['endpoints'] if e['enabled'])}
            save(revision/'progress.json',state)
            if writer:
                save(root/'progress.json',state);save(root/'results.json',results);save(root/'summary.json',module.summarize(plan,results))
            save(study/'pipeline_status.json',{'stage':'experiment','revision':str(revision),'worker_pid':os.getpid(),'completed':len(results),'expected_jobs':450})
    lock.close();health_stopped.set()
    if len(results)!=450:
        save(study/'pipeline_status.json',{'stage':'experiment_stopped','revision':str(revision),'completed':len(results)});return
    save(study/'pipeline_status.json',{'stage':'analysis','revision':str(revision)})
    cmd=read(study/'command.json')
    with (study/'analysis.log').open('ab',buffering=0) as log:
        code=subprocess.call([cmd['python'],str(study/'analysis_source.py'),'--study',str(study)],stdout=log,stderr=subprocess.STDOUT)
    for name in setup.get('completion_hooks',('restore_idle_gpu.py','restore_idle_gpu_a800.py')):
        with (study/'gpu_restore.log').open('ab',buffering=0) as log:
            subprocess.call([cmd['python'],str(study/name),'--study',str(study)],stdout=log,stderr=subprocess.STDOUT)
    save(study/'pipeline_status.json',{'stage':'completed' if code==0 else 'analysis_failed','revision':str(revision),'finished_at':now()})


def launch(study):
    old_active=read(study/'active_execution.json');prior=Path(old_active['revision']);original=read(study/'launch.json')
    actors=[]
    for pid,path in [(original['orchestrator_pid'],study/'run/progress.json'),(old_active['worker_pid'],prior/'progress.json')]:
        cmd=command(pid)
        if cmd and str(study) in cmd:actors.append({'pid':pid,'command':cmd,'progress_path':str(path.resolve())})
    for actor in actors:
        if not read(actor['progress_path']).get('stopping'):raise ValueError('Legacy dispatcher must acknowledge stop dispatch before claiming jobs')
    excluded={key(j):j for a in actors for j in read(a['progress_path'])['active']}
    revision=study/'execution_revisions'/('high_concurrency_'+datetime.now().strftime('%Y%m%d_%H%M%S'));revision.mkdir(parents=True)
    (revision/'runner.py').write_bytes(Path(__file__).read_bytes());(revision/'runner.sha256').write_text(sha(revision/'runner.py')+'\n')
    preserved={str(p):sha(p) for p in (study/'run/jobs').glob('*/*/*/*/result.json')}
    for p,digest in preserved.items():
        if Path(p).with_suffix('.sha256').read_text().strip()!=digest:raise ValueError('Existing checksum mismatch')
    save(revision/'preserved_results.json',preserved)
    mapping={f'http://127.0.0.1:{port}/v1':f'H20:{8000+i}' for i,port in enumerate(range(8000,8004))}
    mapping.update({f'http://127.0.0.1:{28000+i}/v1':f'H20:{8000+i}' for i in range(4)})
    entries=[{'url':f'http://127.0.0.1:{port}/v1','physical_id':f'H20:{port}','enabled':True,'capacity':16} for port in range(8000,8004)]
    entries += [{'url':f'http://127.0.0.1:{28000+i}/v1','physical_id':f'A800:{8000+i}','enabled':False,'capacity':16} for i in range(4)]
    save(revision/'runtime_control.json',{'workers':32,'endpoints':entries,'reason':'User requested higher concurrency. H20 capacity64 now; auxiliary A800 instance has no valid machine and remains disabled until recovered/validated.'})
    save(revision/'revision.json',{'created_at':now(),'legacy_actors':actors,'excluded_inflight':list(excluded.values()),
         'endpoint_to_physical':mapping,'authorization':'User requested higher concurrency across eight replica ports.',
         'algorithm_prompt_generation_tools_scoring_unchanged':True,'completed_answers_never_resampled':True})
    cmd=read(study/'command.json');project=Path(cmd['python']).parents[2]
    for line in (project/'.env').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            k,v=line.split('=',1);os.environ.setdefault(k.strip(),v.strip().strip('\"\''))
    with (revision/'runner.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([cmd['python'],str(revision/'runner.py'),str(study),'--execute','--revision',str(revision)],
             stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    caffeine=subprocess.Popen(['/usr/bin/caffeinate','-dimsu','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    save(revision/'launch.json',{'worker_pid':child.pid,'caffeinate_pid':caffeine.pid,'time':now()})
    print(json.dumps({'revision':str(revision),'worker_pid':child.pid,'caffeinate_pid':caffeine.pid}))


def launch_added_machine(study,config_path):
    extra=read(config_path)
    acceptance=Path(extra['acceptance_path']);handoff=Path(extra['occupancy_handoff_path'])
    if sha(acceptance)!=extra['acceptance_sha256'] or sha(handoff)!=extra['occupancy_handoff_sha256']:
        raise ValueError('Deployment evidence checksum mismatch')
    report=read(acceptance);occupancy=read(handoff)
    if report['status']!='passed' or len(report['results'])!=len(extra['endpoints']) or not all(r['status']=='passed' for r in report['results']):
        raise ValueError('Every new replica must pass acceptance')
    if occupancy['status']!='occupancy_stopped' or occupancy['remaining']:
        raise ValueError('New-machine occupancy must yield before real work')
    old_active=read(study/'active_execution.json');prior=Path(old_active['revision'])
    old={'pid':old_active['worker_pid'],'command':command(old_active['worker_pid']),
         'progress_path':str(prior/'progress.json')}
    if not old['command'] or str(prior/'runner.py') not in old['command']:
        raise ValueError('Current worker identity mismatch; no signal sent')
    if read(prior/'progress.json').get('legacy_running'):
        raise ValueError('A previous migration is still draining')
    entries=read(prior/'runtime_control.json')['endpoints']+extra['endpoints']
    AvailableReplicaPool(entries)  # Validate URL, identity and capacity uniqueness before signaling.
    for entry in extra['endpoints']:
        if not entry['enabled'] or not probe(entry['url'])[0]:raise ValueError('New replica is unavailable')
    for hook in extra.get('completion_hooks',[]):
        if not (study/hook).is_file():raise ValueError('Completion hook missing')
    os.kill(old['pid'],signal.SIGTERM)
    deadline=time.monotonic()+30
    while True:
        state=read(old['progress_path'])
        if state.get('stopping'):break
        if not alive(old):
            state={**state,'active':[],'stopping':True};break
        if time.monotonic()>deadline:raise ValueError('Old worker did not acknowledge drain; no new work started')
        time.sleep(.5)
    revision=study/'execution_revisions'/('third_machine_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    revision.mkdir(parents=True,exist_ok=False)
    (revision/'runner.py').write_bytes(Path(__file__).read_bytes())
    (revision/'runner.sha256').write_text(sha(revision/'runner.py')+'\n')
    preserved={str(p):sha(p) for p in (study/'run/jobs').glob('*/*/*/*/result.json')}
    for p,digest in preserved.items():
        if Path(p).with_suffix('.sha256').read_text().strip()!=digest:raise ValueError('Existing checksum mismatch')
    def result_exists(j):
        return (study/'run/jobs'/j['metric']/f'depth-{j["depth"]}'/j['case_id']/f'repeat-{j["repeat"]:02d}'/'result.json').exists()
    excluded={key(j):j for j in state['active'] if not result_exists(j)}
    plan=read(study/'run/manifest.json')['plan']
    pending=partition_pending(plan['jobs'],excluded,result_exists)
    groups=list(dict.fromkeys((j['metric'],j['depth']) for j in plan['jobs']))
    pending.sort(key=lambda j:(j['repeat'],(groups.index((j['metric'],j['depth']))-plan['case_ids'].index(j['case_id']))%len(groups),plan['case_ids'].index(j['case_id'])))
    if not pending:raise ValueError('No unstarted jobs remain to assign to the new machine')
    save(revision/'preserved_results.json',preserved)
    save(revision/'runtime_control.json',{'workers':32,'endpoints':entries,'resource_mode':'three_machines',
        'reason':'User added a third four-GPU machine; twelve distinct replicas. Existing jobs drain without interruption.'})
    save(revision/'revision.json',{'created_at':now(),'legacy_actors':[old] if alive(old) else [],
        'excluded_inflight':list(excluded.values()),'endpoint_to_physical':{e['url']:e['physical_id'] for e in entries},
        'authorization':extra['authorization'],'algorithm_prompt_generation_tools_scoring_unchanged':True,
        'completed_answers_never_resampled':True,'withhold_final_job_until_legacy_exit':True,
        'exclusive_old_replicas_until_legacy_exit':True,
        'completion_hooks':extra['completion_hooks'],'deployment_config':str(config_path.resolve())})
    save(revision/'partition.json',{'completed':len(preserved),'excluded_inflight':len(excluded),
        'pending':len(pending),'total':len(plan['jobs']),'holdback_job':pending[-1]})
    cmd=read(study/'command.json');project=Path(cmd['python']).parents[2]
    for line in (project/'.env').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            k,v=line.split('=',1);os.environ.setdefault(k.strip(),v.strip().strip('\"\''))
    with (revision/'runner.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([cmd['python'],str(revision/'runner.py'),str(study),'--execute','--revision',str(revision)],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    caffeine=subprocess.Popen(['/usr/bin/caffeinate','-dimsu','-w',str(child.pid)],stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    save(revision/'launch.json',{'worker_pid':child.pid,'caffeinate_pid':caffeine.pid,'time':now()})
    print(json.dumps({'revision':str(revision),'worker_pid':child.pid,'caffeinate_pid':caffeine.pid,
         'legacy_worker_draining':old['pid'],'total_physical_capacity':sum(e['capacity'] for e in entries)}),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('study',type=Path);parser.add_argument('--execute',action='store_true');parser.add_argument('--revision',type=Path)
    parser.add_argument('--add-endpoints-config',type=Path)
    args=parser.parse_args();study=args.study.resolve()
    if args.add_endpoints_config:return launch_added_machine(study,args.add_endpoints_config)
    return execute(study,args.revision) if args.execute else launch(study)


if __name__=='__main__':main()
