"""Opt-in nonpatient Docker contracts; never makes a model/API request."""
import json
import os
import socket
import threading
import time
from pathlib import Path

import pytest

from ama.research.budget import Deadline
from ama.research.config import ResearchConfig
from ama.research.files import digest, json_bytes
from ama.research.runtime import DockerRuntime, docker, engine_identity, policy_identity
from ama.research.rootless_rpc import daemon_pid
from ama.research.session import ResearchSession
from tests.research.test_research import SUBMISSION

pytestmark = [pytest.mark.research_docker,
              pytest.mark.skipif(os.environ.get('RUN_RESEARCH_DOCKER')!='1', reason='explicit Docker opt-in required')]
IMAGE=os.environ.get('AMA_RESEARCH_IMAGE','ama-scientific-research:swerex-1.4.0')


@pytest.fixture(scope='module')
def report():
    value={'schema':'ama-research-isolation-v1','created_at':time.time(),
           'image_id':json.loads(docker('image','inspect',IMAGE).stdout)[0]['Id'],
           'engine':engine_identity(),'policy_sha256':policy_identity(),'checks':{},'details':{}}
    yield value
    path=Path(os.environ.get('AMA_RESEARCH_RECEIPT','runs/research-isolation.json')).resolve()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


@pytest.fixture
def factory(tmp_path):
    runtimes=[]
    def make(**kw):
        root=(tmp_path/str(len(runtimes))).resolve();root.mkdir();(root/'input').mkdir()
        (root/'input/context.json').write_text('{"synthetic":true}')
        cfg=ResearchConfig(image=IMAGE,model='unused',model_config_path=Path('unused'),data_class='synthetic',**kw)
        events=[]
        runtime=DockerRuntime(cfg,root,Deadline(300,30),lambda kind,**fields:events.append({'kind':kind,**fields}))
        runtime.test_events=events
        runtimes.append(runtime)
        runtime.start()
        return runtime
    yield make
    for runtime in runtimes:
        runtime.close()


def test_native_persistence_exit_codes_logs_and_proxy(factory,report,monkeypatch):
    for key in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy','all_proxy']:
        monkeypatch.setenv(key,'http://127.0.0.1:1')
    monkeypatch.setenv('SYNTHETIC_SECRET_KEY','MUST_NOT_ENTER_CONTAINER')
    runtime=factory()
    result=runtime.execute("python -c \"open('state.txt','w').write('42')\"\nRscript -e \"saveRDS(21, 'value.rds')\"")
    assert result['exit_code']==0,result
    result=runtime.execute("python -c \"assert open('state.txt').read()=='42'\"\nRscript -e \"stopifnot(readRDS('value.rds')*2 == 42)\"")
    assert result['exit_code']==0,result
    assert runtime.execute('exit 7')['exit_code']==7
    large=runtime.execute("python -c \"print('x'*200000)\"")
    assert large['output_bytes']>200000 and large['truncated']
    assert len(large['output'].encode())<=65536
    assert (runtime.root/large['log']).stat().st_size>200000
    assert runtime.execute("test -z \"$SYNTHETIC_SECRET_KEY\" && test ! -S /var/run/docker.sock && test ! -w /input/context.json && test ! -w /etc/passwd")['exit_code']==0
    assert runtime.execute("python -c \"import os; assert os.getuid()!=0; assert not any(os.environ.get(x) for x in ['HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'])\"")['exit_code']==0
    inspect=json.loads(docker('inspect',runtime.name).stdout)[0]
    assert inspect['HostConfig']['ReadonlyRootfs'] and inspect['HostConfig']['CapDrop']==['ALL']
    assert not inspect['HostConfig']['PortBindings']
    assert inspect['HostConfig']['Memory']==4*1024**3
    assert any(x['kind']=='cgroup_resources' and 'memory.peak' in x['measurements'] for x in runtime.test_events)
    report['checks']['proxy']=True
    report['details']['runtime_contract']={'persistent_files':True,'persistent_process_variables':False,'check':'silent'}


def test_timeout_orphan_cleanup_preserves_work(factory,report):
    runtime=factory(command_seconds=1)
    runtime.write('retained.txt','before timeout')
    with pytest.raises(RuntimeError,match='command failed or ambiguous'):
        runtime.execute("(sleep 3; echo orphan > /work/orphan.txt) &\nsleep 20")
    assert runtime.closed
    time.sleep(3.2)
    assert not (runtime.work/'orphan.txt').exists()
    assert (runtime.work/'retained.txt').read_text()=='before timeout'
    assert docker('inspect',runtime.name,check=False).returncode!=0
    assert (runtime.audit/'processes-on-error.txt').exists()
    report['checks']['timeout']=True


def test_oom_preserves_work_and_records_events(factory,report):
    runtime=factory(memory_mib=256)
    runtime.write('retained.txt','before OOM')
    try:
        result=runtime.execute("python -c \"x=bytearray(1024*1024*1024); print(len(x))\"")
        assert result['exit_code']!=0
    except RuntimeError:
        pass
    assert (runtime.work/'retained.txt').read_text()=='before OOM'
    events=json.dumps(runtime.test_events)
    runtime.close()
    assert 'memory.events' in events or any(e.get('state',{}).get('OOMKilled') for e in runtime.test_events)
    report['checks']['oom']=True


def test_seal_pauses_concurrent_writer_exact_bytes_and_stops(factory,report):
    runtime=factory()
    class Provider:
        episode_id='synthetic';turn_id='t1';ids=set()
    class Recorder:
        run_dir=runtime.root.parent
    session=ResearchSession(runtime.config,Provider(),Recorder(),runtime.deadline)
    session.runtime=runtime
    session.successful_commands=1
    runtime.write('changing.txt','initial')
    value={**SUBMISSION,'artifacts':['changing.txt']}
    runtime.write('result.json',json.dumps(value))
    assert runtime.execute("(while true; do printf '%s' \"$RANDOM\" > changing.txt; sleep .01; done) &")['exit_code']==0
    result=session.submit('result.json')
    assert result['status']=='sealed' and runtime.closed
    identity=session.sealed['identity']
    sealed=session.root/'sealed'
    assert digest((sealed/'artifact-00').read_bytes())==identity['artifacts'][0]['sha256']
    assert digest((sealed/'submission.json').read_bytes())==identity['submission_sha256']
    saved=(runtime.work/'changing.txt').read_bytes();time.sleep(.1)
    assert (runtime.work/'changing.txt').read_bytes()==saved
    with pytest.raises(RuntimeError):runtime.write('forbidden','x')
    with pytest.raises(RuntimeError):runtime.execute('true')
    report['checks']['seal']=True


def connect(host,port):
    try:
        with socket.create_connection((host,port),timeout=2):return True
    except OSError:return False


def sandbox_connect(runtime,host,port):
    command="python - <<'PY'\nimport socket\ntry:\n s=socket.create_connection("+repr((host,port))+",timeout=1);s.close();print('REACHABLE')\nexcept OSError:\n print('BLOCKED')\nPY"
    result=runtime.execute(command)
    assert result['exit_code']==0,result
    return result['output'].strip()=='REACHABLE'


def test_positive_control_network_isolation(factory,report):
    # No application requests to clinical services: TCP handshakes only.
    endpoints={'nas':(os.environ.get('AMA_RESEARCH_NAS_HOST','10.214.105.104'),445),
               'dgx':(os.environ.get('AMA_RESEARCH_DGX_HOST','10.214.105.106'),8000),
               'external':('1.1.1.1',443)}
    for name,(host,port) in endpoints.items():
        assert connect(host,port),'Positive host control unavailable: '+name
    listener=socket.socket();listener.bind(('0.0.0.0',0));listener.listen(32)
    port=listener.getsockname()[1]
    stop=threading.Event()
    def accept():
        listener.settimeout(.1)
        while not stop.is_set():
            try:
                conn,_=listener.accept();conn.close()
            except socket.timeout:pass
            except OSError:return
    thread=threading.Thread(target=accept,daemon=True);thread.start()
    try:
        # Normal-bridge control proves the exact host listener address works.
        host = endpoints['dgx'][0] if daemon_pid() is not None else 'host.docker.internal'
        code=("import socket,json,sys;ip=socket.gethostbyname(sys.argv[1]);"
              "s=socket.create_connection((ip,int(sys.argv[2])),2);s.close();print(json.dumps(ip))")
        control=docker('run','--rm','--network','bridge',IMAGE,'python','-c',code,host,str(port),timeout=20)
        host_ip=json.loads(control.stdout)
        a,b=factory(),factory()
        endpoint = ('127.0.0.1', b.rootless_rpc.port) if b.rootless_rpc else (b.ip, 8000)
        assert connect(*endpoint),'Positive other-case control unavailable'
        endpoints['host_gateway']=(host_ip,port)
        endpoints['other_case']=(b.ip,8000)
        for name,(host,service) in endpoints.items():
            assert not sandbox_connect(a,host,service),'Restricted case can reach '+name
            report['checks'][name]=True
            report['details'][name]={'positive_control':True,'blocked_from_case':True,'host':host,'port':service}
        gateway=a.ip.rsplit('.',1)[0]+'.1'
        assert not sandbox_connect(a,gateway,port),'Restricted case reaches bridge gateway listener'
        assert not sandbox_connect(a,'host.docker.internal',port),'Restricted case resolves/reaches host alias'
        report['details']['gateway_mode']='internal_with_output_firewall'
    finally:
        stop.set();listener.close();thread.join(timeout=1)


def test_native_delegation_repair_seal_evidence_decision(tmp_path,monkeypatch,report):
    from ama.runner import execute
    from tests.research.test_research import dataset,Parent,child_model
    import ama.research.session as module
    child=child_model(repair=True)
    monkeypatch.setattr(module.Model,'from_config',lambda *a,**kw:child)
    cfg=ResearchConfig(image=IMAGE,model='unused',model_config_path=Path('unused'),data_class='synthetic')
    run=execute(dataset(tmp_path.resolve()/'data'),Parent(),research_config=cfg,runs_root=tmp_path.resolve()/'runs')
    row=json.loads((run/'decisions.jsonl').read_text().splitlines()[0])
    assert row['decision']['answer']=={'mean':4}
    assert row['output_validation']['citations']=='valid'
    job=next((run/'research').iterdir())
    assert (job/'sealed/submission.json').exists()
    assert 'submission_rejected' in (job/'events.jsonl').read_text()
    assert not (job/'work/MUST_NOT_EXECUTE').exists()
    assert len(child.requests)==5
    report['checks']['generic_e2e']=True


def test_workspace_monitor_stops_over_limit(factory,report):
    runtime=factory(workspace_mib=1)
    with pytest.raises(RuntimeError):
        runtime.execute("python -c \"open('large.bin','wb').write(b'x'*2000000)\"")
    assert runtime.closed
    assert (runtime.work/'large.bin').exists()
    report['checks']['workspace_monitor']=True


def test_native_synthetic_chat_progress_demo(tmp_path,monkeypatch,capsys,report):
    from ama.runner import execute
    from tests.research.test_research import dataset,Parent,child_model
    import ama.research.session as module
    from tests.support.fakes import FakeModel
    replies=list(child_model(repair=True).replies)
    replies[0]['content']='Synthetic child: I will calculate and check the three-value mean.'
    child=FakeModel(*replies)
    monkeypatch.setattr(module.Model,'from_config',lambda *a,**kw:child)
    cfg=ResearchConfig(image=IMAGE,model='unused',model_config_path=Path('unused'),data_class='synthetic')
    run=execute(dataset(tmp_path.resolve()/'data'),Parent(),mode='chat',episode_ids=['case'],
                input_fn=lambda _: '/quit',research_config=cfg,research_display='verbose',
                runs_root=tmp_path.resolve()/'runs')
    output=capsys.readouterr().out
    assert output.count('Synthetic child:')==1
    assert '已接受，开始执行' in output and '成功结束（退出码 0）' in output
    assert 'combined stdout/stderr:' in output
    assert '[research] 提交校验未通过' in output
    assert output.count('[research] 研究结束：')==1 and '"sealed_evidence": true' in output
    assert 'MUST_NOT_EXECUTE' not in output
    assert 'findings' in output and 'limitations' in output  # full parent return
    job=next((run/'research').iterdir())
    assert (job/'sealed/submission.json').exists() and len(child.requests)==5
    report['checks']['chat_progress']=True
    if os.environ.get('AMA_RESEARCH_CHAT_DEMO')=='1':
        print('\n--- SYNTHETIC CHAT DISPLAY DEMO (no model/API/patient data) ---\n'+output)


def test_native_model_disconnect_preserves_execution_and_seals(tmp_path, monkeypatch, report):
    from http.client import RemoteDisconnected
    from ama.runner import execute
    from tests.research.test_research import dataset, Parent, child_model
    from tests.research.test_model_retry import transport_script
    from tests.research.test_responses import model as responses_model
    import ama.research.session as module
    replies = list(child_model().replies)
    requests = transport_script(monkeypatch, [*replies[:2], RemoteDisconnected(), replies[2]])
    child = responses_model(monkeypatch)
    monkeypatch.setattr(module.Model, 'from_config', lambda *a, **kw: child)
    cfg = ResearchConfig(image=IMAGE, model='unused', model_config_path=Path('unused'), data_class='synthetic')
    run = execute(dataset(tmp_path.resolve()/'data'), Parent(), research_config=cfg,
                  runs_root=tmp_path.resolve()/'runs')
    row = json.loads((run/'decisions.jsonl').read_text().splitlines()[0])
    assert row['decision']['answer'] == {'mean': 4}
    assert row['output_validation']['citations'] == 'valid'
    job = next((run/'research').iterdir())
    events = [json.loads(line) for line in (job/'events.jsonl').read_text().splitlines()]
    assert sum(e['kind'] == 'sandbox_exec' for e in events) == 1
    assert sum(e['kind'] == 'research_model_error' for e in events) == 1
    assert (job/'sealed/submission.json').exists() and len(requests) == 4
    assert not (job/'work/MUST_NOT_EXECUTE').exists()
    manifest = json.loads((run/'manifest.json').read_text())
    assert manifest['research']['accounting']['child']['calls'] == 4
    assert manifest['research']['accounting']['child']['usage_complete'] is False
    report['checks']['model_retry'] = True
