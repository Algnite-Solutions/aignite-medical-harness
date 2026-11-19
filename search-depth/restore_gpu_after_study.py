"""One-shot idle occupancy restoration after this experiment; no recurring polling."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import pty
import select
import shlex
import subprocess
import sys
import time
import base64
import urllib.request


REMOTE=r'''
from pathlib import Path
import datetime,json,os,subprocess,time
def processes():
    result={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            parts=(entry/'cmdline').read_bytes().split(b'\0')
            text=b' '.join(parts).decode(errors='replace')
            parent=int((entry/'stat').read_text().split()[3])
            result[int(entry.name)]=(text,parent,parts)
        except (OSError,ValueError):pass
    return result
def gpu():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    values={int(row.split(',')[0]):int(row.split(',')[1]) for row in text.strip().splitlines()}
    if set(values)!={0,1,2,3}:raise ValueError('Unexpected GPU inventory')
    return values
def run():
    proc=processes()
    existing=[pid for pid,(cmd,parent,parts) in proc.items() if b'/ossfs/workspace/gpu_load_test.py' in parts]
    if existing:return {'status':'occupancy_already_running','pids':existing,'gpu':gpu()}
    busy=[(pid,cmd) for pid,(cmd,parent,parts) in proc.items() if any(token in cmd.lower() for token in
        ('torchrun','deepspeed','accelerate launch','train.py','torch.distributed.run'))]
    if busy:return {'status':'skipped_actual_task','processes':busy}
    known={pid for pid,(cmd,parent,parts) in proc.items() if 'sglang' in cmd.lower() or 'embedding' in cmd.lower()}
    for _ in range(6):known.update(pid for pid,(_,parent,_) in proc.items() if parent in known)
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    compute={int(row.strip()) for row in text.splitlines() if row.strip().isdigit()}
    if compute-known:return {'status':'skipped_unknown_gpu_process','pids':sorted(compute-known)}
    first=gpu();time.sleep(5);second=gpu()
    if any(first.values()) or any(second.values()):return {'status':'skipped_gpu_busy','first':first,'second':second}
    script=Path('/ossfs/workspace/gpu_load_test.py');python=Path('/root/venvs/sglang/bin/python')
    if not script.is_file() or not python.is_file():raise ValueError('Occupancy script/runtime missing')
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    log=Path('/ossfs/workspace')/('gpu_load_test_'+stamp+'.log')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',LD_LIBRARY_PATH='/usr/lib64:'+os.environ.get('LD_LIBRARY_PATH',''))
    with log.open('ab',buffering=0) as stream:
        child=subprocess.Popen([str(python),'-u',str(script)],stdin=subprocess.DEVNULL,stdout=stream,
                                stderr=subprocess.STDOUT,env=env,start_new_session=True)
    Path('/ossfs/workspace/gpu_load_test.pid').write_text(str(child.pid)+'\n')
    time.sleep(8)
    proc=processes();children=[pid for pid,(_,parent,_) in proc.items() if parent==child.pid]
    result={'status':'occupancy_started','pid':child.pid,'children':children,'log':str(log),'gpu':gpu()}
    if child.poll() is not None or len(children)<4 or not all(result['gpu'].values()):result['status']='occupancy_start_verification_failed'
    Path('/ossfs/workspace/gpu_load_test_latest.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
try:result=run()
except Exception as exc:result={'status':'skipped_uncertain','error':type(exc).__name__+': '+str(exc)}
print('GPU_RESTORE_BEGIN'+json.dumps(result)+'GPU_RESTORE_END',flush=True)
'''


def restore(port=55656,timeout=65):
    master,slave=pty.openpty()
    process=subprocess.Popen(['ssh','-tt','-o','ConnectTimeout=10','-p',str(port),'127.0.0.1'],
        stdin=slave,stdout=slave,stderr=slave,close_fds=True)
    os.close(slave)
    data=b'';start=time.monotonic();enter=False;sent=False
    try:
        while time.monotonic()-start<timeout:
            if not enter and time.monotonic()-start>.5:
                os.write(master,b'\n');enter=True
            ready,_,_=select.select([master],[],[],.3)
            if ready:
                try:part=os.read(master,65536)
                except OSError:break
                if not part:break
                data+=part
            if not sent and b'workflow_63360322' in data:
                code='import base64;exec(base64.b64decode('+repr(base64.b64encode(REMOTE.encode()).decode())+'))'
                os.write(master,('stty -echo\npython3 -c '+shlex.quote(code)+'\n').encode());sent=True;data=b''
            begin=data.find(b'GPU_RESTORE_BEGIN');end=data.find(b'GPU_RESTORE_END',begin+17) if begin>=0 else -1
            if begin>=0 and end>=0:return json.loads(data[begin+len(b'GPU_RESTORE_BEGIN'):end])
        return {'status':'connection_or_verification_failed','ssh_port':port}
    finally:
        try:os.write(master,b'exit\n\n~.\n')
        except OSError:pass
        try:process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=2)
            except subprocess.TimeoutExpired:process.kill()
        os.close(master)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',required=True,type=Path)
    args=parser.parse_args();study=args.study
    result={'status':'skipped_uncertain'}
    try:
        summary=json.loads((study/'run/summary.json').read_text())
        if summary.get('status')!='completed':raise ValueError('Experiment not complete')
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        def active(value):
            if isinstance(value,dict):
                if value.get('status') in ('running','queued','loading','generating') or value.get('running') is True or value.get('busy') is True:return True
                return any(active(v) for v in value.values())
            return any(active(v) for v in value) if isinstance(value,list) else False
        for endpoint in ('/api/sessions','/api/medthink/runs','/api/tool-tests'):
            with opener.open('http://127.0.0.1:7860'+endpoint,timeout=5) as response:
                if active(json.load(response)):raise ValueError('UI has an active actual task')
        commands=subprocess.check_output(['ps','-axo','command'],text=True).splitlines()
        if any(('run_metrics_v2.py' in cmd and '--execute' in cmd) or
               ('medthink' in cmd.lower() and '/runner.py' in cmd) for cmd in commands):
            raise ValueError('Another actual batch worker is active')
        result=restore()
    except Exception as exc:result={'status':'skipped_uncertain','error':type(exc).__name__+': '+str(exc)}
    result['time']=datetime.now(timezone.utc).isoformat()
    (study/'gpu_restore_status.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
