"""Transport-only execution revision. Frozen answers, prompts and weights are reused."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

ARMS=('direct_vlm','agent_no_confidence','reliability_agent')


def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2));tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arm_run(root,revision):
    sys.path[:0]=[str(root/'snapshot/scripts'),str(root/'snapshot/src')]
    import medthink_optimization as frozen
    from medthink_optimization_data import OptimizationDataset
    original=OptimizationDataset.row;limit=threading.BoundedSemaphore(8);write_lock=threading.Lock()
    def resilient(self,key):
        for attempt in range(4):
            try:
                with limit:return original(self,key)
            except OSError as exc:
                message=str(exc)
                transient=any(s in message.lower() for s in ('remote end closed','connection reset','timed out','connection refused','urlopen error','http error 5','http error 429'))
                integrity=any(s in message.lower() for s in ('digest differs','bytes differ','checksum'))
                with write_lock:
                    with (revision/(root.name+'_image_transport.jsonl')).open('a') as f:
                        f.write(json.dumps({'time':time.time(),'case_id':key,'attempt':attempt+1,'error':message,'pre_model_only':True})+'\n')
                if integrity or not transient or attempt==3:raise
                time.sleep(2**attempt)
    OptimizationDataset.row=resilient
    frozen.run_arm(root)


def active(pid,arm_root):
    if not pid:return False
    p=subprocess.run(['ps','-p',str(pid),'-o','command='],capture_output=True,text=True)
    return p.returncode==0 and str(arm_root) in p.stdout and ('medthink_optimization.py' in p.stdout or 'medthink_resume_optimization.py' in p.stdout)


def manager(root,revision):
    import fcntl
    lock=(root/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sys.path[:0]=[str(root/'snapshot/scripts'),str(root/'snapshot/src')]
    from medthink_optimization import policy
    policy(root)
    adopted=read(revision/'adopted_processes.json');pids={arm:adopted.get(arm,{}).get('pid') for arm in ARMS}
    attempts=Counter();stop=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:stop.set());signal.signal(signal.SIGINT,lambda *_:stop.set())
    expected=read(root/'experiment.json')['expected'];failed=[]
    while True:
        groups={arm:read(root/'arms'/arm/'progress.json') for arm in ARMS}
        for arm in ARMS:
            target=root/'arms'/arm
            if active(pids[arm],target) or groups[arm]['completed']==groups[arm]['expected'] or arm in failed:continue
            if stop.is_set():continue
            if attempts[arm]>=3:failed.append(arm);continue
            attempts[arm]+=1
            cmd=[sys.executable,str(Path(__file__).resolve()),'arm','--out',str(target),'--revision',str(revision)]
            env=os.environ.copy();env['PYTHONPATH']=str(target/'snapshot/src')
            proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=(revision/f'{arm}_resume_{attempts[arm]}.log').open('ab'),stderr=subprocess.STDOUT,env=env)
            pids[arm]=proc.pid;save(revision/f'{arm}_resume_{attempts[arm]}.json',{'pid':proc.pid,'command':cmd})
        running={arm:active(pids[arm],root/'arms'/arm) for arm in ARMS}
        if stop.is_set():
            for arm,is_running in running.items():
                if is_running:os.kill(pids[arm],signal.SIGTERM)
        completed=sum(g['completed'] for g in groups.values());live={arm+'/'+key:value for arm,g in groups.items() for key,value in g.get('active',{}).items() if running[arm]}
        status='completed' if completed==expected and not any(running.values()) else 'draining' if stop.is_set() else 'running' if any(running.values()) else 'driver_failed'
        save(root/'progress.json',{'status':status,'completed':completed,'expected':expected,'active':live,'groups':groups,'updated_at':time.time(),'execution_revision':str(revision),'failed_arms':failed})
        save(root/'child_processes.json',{arm:{'pid':pids[arm],'running':running[arm],'recovery_attempts':attempts[arm]} for arm in ARMS})
        if not any(running.values()):break
        time.sleep(5)
    old=read(revision/'preserved_results_sha256.json')
    mismatches=[name for name,digest in old.items() if sha(root/name)!=digest]
    save(revision/'preserved_results_final_check.json',{'verified':len(old),'mismatches':mismatches,'no_answer_redraw':True})
    if mismatches:raise ValueError('A preserved generated result changed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['manager','arm']);p.add_argument('--out',type=Path,required=True);p.add_argument('--revision',type=Path,required=True)
    a=p.parse_args();root=a.out.resolve();revision=a.revision.resolve()
    if a.action=='arm':arm_run(root,revision)
    else:manager(root,revision)
