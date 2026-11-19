"""One-shot GPU handoff for local Search runs; never a recurring monitor."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import pty
import re
import select
import shlex
import subprocess
import time

REMOTE = r'''
from pathlib import Path
from datetime import datetime,timezone
import json,os,signal,subprocess,time,urllib.request
def inventory():
    result={}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:result[int(p.name)]=(int((p/'stat').read_text().split()[3]),(p/'cmdline').read_bytes().split(b'\0'))
        except (OSError,ValueError):pass
    return result
def live(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().split()[2]!='Z'
    except FileNotFoundError:return False
def utilization():
    text=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    values={int(l.split(',')[0]):int(l.split(',')[1]) for l in text.strip().splitlines()}
    assert set(values)==set(GPU_IDS),'Unexpected GPU inventory'
    return values
def model_idle():
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for port in MODEL_PORTS:
        with opener.open(f'http://127.0.0.1:{port}/v1/loads',timeout=5) as response:
            load=json.load(response)['aggregate']
        if any(load[k] for k in ('total_running_reqs','total_waiting_reqs','total_reqs')):return False
    return True
def run():
    proc=inventory();owners={p for p,(_,parts) in proc.items() if b'/ossfs/workspace/gpu_load_test.py' in parts}
    owned=set(owners)
    for _ in range(10):owned.update(p for p,(parent,_) in proc.items() if parent in owned)
    if ACTION=='release':
        if not owners:return {'status':'occupancy_not_running'}
        for pid in owners:os.kill(pid,signal.SIGTERM)
        time.sleep(2)
        for pid in owned:
            if live(pid):os.kill(pid,signal.SIGTERM)
        for _ in range(12):
            if not any(live(p) for p in owned):break
            time.sleep(1)
        remaining=[p for p in owned if live(p)]
        return {'status':'occupancy_stopped' if not remaining else 'stop_failed','owned':sorted(owned),'remaining':remaining}
    if owners:return {'status':'occupancy_already_running','pids':sorted(owners),'gpu':utilization()}
    busy=[p for p,(_,parts) in proc.items() if any(t in b' '.join(parts).lower() for t in [b'torchrun',b'deepspeed',b'train.py',b'torch.distributed.run'])]
    if busy:return {'status':'skipped_actual_task','pids':busy}
    known={p for p,(_,parts) in proc.items() if b'sglang.launch_server' in parts or b'/ossfs/workspace/serve_embedding.py' in parts}
    for _ in range(12):known.update(p for p,(parent,_) in proc.items() if parent in known)
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    compute={int(l.strip()) for l in text.splitlines() if l.strip().isdigit()}
    if OWNERSHIP_FILE:
        ownership=json.loads(Path(OWNERSHIP_FILE).read_text())
        assert ownership['prelaunch_compute_empty'] is True
        for owner in ownership['controllers']:
            assert live(owner['pid']) and 'sglang.launch_server' in b' '.join(proc[owner['pid']][1]).decode()
            assert Path(f"/proc/{owner['pid']}/stat").read_text().split()[21]==owner['starttime']
        known.update(ownership['compute_host_pids'])
    if compute-known:return {'status':'skipped_unknown_gpu_process','pids':sorted(compute-known)}
    if not model_idle():return {'status':'skipped_actual_task'}
    first=utilization();time.sleep(5);second=utilization()
    if not model_idle():return {'status':'skipped_actual_task'}
    if any(first.values()) or any(second.values()):return {'status':'skipped_gpu_busy','first':first,'second':second}
    script=Path('/ossfs/workspace/gpu_load_test.py');python=Path('/root/venvs/sglang/bin/python')
    assert script.is_file() and python.is_file(),'Occupancy runtime missing'
    log=Path(LOG_DIRECTORY)/('gpu_load_test_search_ui_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.log')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(map(str,GPU_IDS)),LD_LIBRARY_PATH=LIBRARY_PREFIX+os.environ.get('LD_LIBRARY_PATH',''))
    with log.open('ab',buffering=0) as out:
        child=subprocess.Popen([str(python),'-u',str(script)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    Path('/ossfs/workspace/gpu_load_test.pid').write_text(str(child.pid)+'\n')
    if EXTRA_PIDFILE:Path(EXTRA_PIDFILE).write_text(str(child.pid)+'\n')
    time.sleep(8);gpu=utilization();children=[p for p,(parent,_) in inventory().items() if parent==child.pid]
    return {'status':'occupancy_started' if child.poll() is None and len(children)>=len(GPU_IDS) and all(gpu.values()) else 'start_failed','pid':child.pid,'children':children,'gpu':gpu,'log':str(log)}
try:result=run()
except Exception as exc:result={'status':'uncertain','error':type(exc).__name__+': '+str(exc)}
result['time']=datetime.now(timezone.utc).isoformat()
print('SEARCH_GPU_BEGIN'+json.dumps(result)+'SEARCH_GPU_END',flush=True)
'''


PROFILES = {
    'l20': {'workflow':'63450194','script':'connect_aistudio_l20x4.sh','env':'AISTUDIO_L20X4_SSH_PORT','prefix':'ama-l20x4',
            'directory':'/root/deploy_qwen38_27b_20261028','gpus':list(range(4)),
            'ports':list(range(8000,8004)),'library':'/usr/lib64:','ownership_file':None},
    'h20': {'workflow':'63360322','script':'connect_aistudio.sh','env':'AISTUDIO_SSH_PORT','prefix':'ama-aistudio',
            'directory':'/root/deploy_qwen38_27b_20261028','gpus':[0,1,2,3],'ports':[8000,8001,8002,8003],'library':'/usr/lib64:'},
    'l20x': {'workflow':'63430098','script':'connect_aistudio_h20b.sh','env':'AISTUDIO_H20B_SSH_PORT','prefix':'ama-h20b',
            'directory':'/root/deploy_qwen38_27b_20261028','gpus':[0,1,2,3],'ports':[8000,8001,8002,8003],
            'library':'/usr/lib64:'},
    'a100': {'workflow':'63180104','script':'connect_aistudio_a100.sh','env':'AISTUDIO_A100_SSH_PORT','prefix':'ama-a100',
            'directory':'/root/deploy_qwen35_a100_63180104_20261026_1733','gpus':[0,1],'ports':[8000,8001],
            'library':'/usr/local/cuda/compat:/usr/lib64:'},
}


def ssh_port(repo, host="h20"):
    profile=PROFILES[host]
    value=os.environ.get(profile['env'])
    if not value:
        text=(Path(repo)/'scripts'/profile['script']).read_text()
        pattern=re.escape(profile['env'])+r':-([0-9]+)'
        match=re.search(pattern,text) or re.search(r'PORT="\$\{1:-([0-9]+)\}',text)
        value=match[1] if match else ''
    if not value.isdigit() or not 1 <= int(value) <= 65535:
        raise ValueError("AI Studio SSH port unavailable")
    return int(value)


def handoff(repo, action, timeout=65, *, host="h20"):
    if action not in {"release", "restore"}:
        raise ValueError("Invalid GPU handoff action")
    if host not in PROFILES:
        raise ValueError("Unknown GPU host")
    profile=PROFILES[host]
    workflow = profile["workflow"]
    try:
        port = ssh_port(repo, host)
    except (OSError, ValueError) as exc:
        return {"status": "connection_failed", "error": str(exc)}
    master, slave = pty.openpty()
    prefix = profile["prefix"]
    control = f"/tmp/{prefix}-{os.getuid()}-{port}.sock"
    process = subprocess.Popen(["ssh", "-tt", "-S", control, "-o", "ConnectTimeout=8", "-o", "BatchMode=yes",
                                "-p", str(port), "127.0.0.1"], stdin=slave, stdout=slave, stderr=slave, close_fds=True)
    os.close(slave)
    data, started, entered, sent = b"", time.monotonic(), False, False
    try:
        while time.monotonic() - started < timeout:
            if not entered and time.monotonic() - started > .4:
                os.write(master, b"\n"); entered = True
            ready, _, _ = select.select([master], [], [], .2)
            if ready:
                try:
                    part = os.read(master, 65536)
                except OSError:
                    break
                if not part:
                    break
                data += part
            if not sent and ("workflow_" + workflow).encode() in data:
                directory = profile["directory"]
                source = ("ACTION=" + repr(action) + "\nLOG_DIRECTORY=" + repr(directory) +
                          "\nEXTRA_PIDFILE=" + repr(directory + "/gpu_load_test.pid" if host != "h20" else None) + "\nGPU_IDS="+repr(profile['gpus'])+"\nMODEL_PORTS="+repr(profile['ports'])+
                          "\nLIBRARY_PREFIX="+repr(profile['library'])+
                          "\nOWNERSHIP_FILE="+repr(profile.get('ownership_file', directory+'/gpu_ownership.json' if host in {'a100','l20'} else None))+"\n" + REMOTE)
                encoded = base64.b64encode(source.encode()).decode()
                command = "import base64;exec(base64.b64decode(" + repr(encoded) + "))"
                os.write(master, ("stty -echo\npython3 -c " + shlex.quote(command) + "\n").encode())
                sent = True; data = b""
            match = re.search(rb"SEARCH_GPU_BEGIN([^\r\n]+)SEARCH_GPU_END", data)
            if match:
                return {**json.loads(match[1]), "ssh_port": port, "workflow": workflow, "host": host}
        return {"status": "connection_failed", "ssh_port": port,
                "error": f"Cannot verify workflow_{workflow} and GPU handoff. Check the current SSH connection."}
    finally:
        try:
            os.write(master, b"exit\n")
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
        os.close(master)
