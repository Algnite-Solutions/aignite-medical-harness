"""Detach the frozen experiment, then run its offline analysis and idle-GPU hook."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def save(path,value):
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    temp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('study',type=Path)
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args()
    study=args.study.resolve()
    command=json.loads((study/'command.json').read_text())
    if not args.worker:
        project=Path(command['python']).parents[2]
        for line in (project/'.env').read_text().splitlines():
            if line.strip() and not line.lstrip().startswith('#') and '=' in line:
                key,value=line.split('=',1)
                os.environ.setdefault(key.strip(),value.strip().strip('\"\''))
        if (study/'launch.json').exists():
            raise RuntimeError('A launch record already exists; inspect it before restarting')
        entry=study/'orchestrator.py'
        entry.write_bytes(Path(__file__).read_bytes())
        with (study/'orchestrator.log').open('ab',buffering=0) as log:
            process=subprocess.Popen([command['python'],str(entry),str(study),'--worker'],
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        caffeinate=subprocess.Popen(['/usr/bin/caffeinate','-dimsu','-w',str(process.pid)],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        save(study/'launch.json',{'started_at':datetime.now(timezone.utc).isoformat(),
             'orchestrator_pid':process.pid,'caffeinate_pid':caffeinate.pid,'study':str(study)})
        print(json.dumps({'study':str(study),'orchestrator_pid':process.pid,'caffeinate_pid':caffeinate.pid}))
        return
    with (study/'runner.log').open('ab',buffering=0) as log:
        child=subprocess.Popen([command['python'],command['entry'],*command['args'],'--execute'],
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=study/'execution')
        save(study/'pipeline_status.json',{'stage':'experiment','worker_pid':child.pid,'expected_jobs':450})
        def stop(signum,frame):
            if child.poll() is None: child.send_signal(signal.SIGTERM)
        signal.signal(signal.SIGTERM,stop)
        signal.signal(signal.SIGINT,stop)
        code=child.wait()
    if code!=0:
        save(study/'pipeline_status.json',{'stage':'experiment_stopped','returncode':code,
             'message':'Saved results preserved. Final difficulty analysis has not run.'})
        return
    analysis=study/'analysis_source.py'
    if not analysis.exists():
        save(study/'pipeline_status.json',{'stage':'analysis_source_missing','experiment_returncode':0})
        return
    save(study/'pipeline_status.json',{'stage':'analysis','experiment_returncode':0})
    with (study/'analysis.log').open('ab',buffering=0) as log:
        analysis_code=subprocess.call([command['python'],str(analysis),'--study',str(study)],
                                      stdout=log,stderr=subprocess.STDOUT)
    restore=study/'restore_idle_gpu.py'
    restore_code=None
    if restore.exists():
        with (study/'gpu_restore.log').open('ab',buffering=0) as log:
            restore_code=subprocess.call([command['python'],str(restore),'--study',str(study)],
                stdout=log,stderr=subprocess.STDOUT)
    save(study/'pipeline_status.json',{'stage':'completed' if analysis_code==0 else 'analysis_failed',
         'experiment_returncode':0,'analysis_returncode':analysis_code,'gpu_restore_returncode':restore_code,
         'finished_at':datetime.now(timezone.utc).isoformat()})


if __name__=='__main__': main()
