#!/usr/bin/env python3
"""Freeze and run the current Web search protocol, in an isolated six-replica study."""
from __future__ import annotations
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime
import fcntl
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
import urllib.request
from zoneinfo import ZoneInfo

SELF = Path(__file__).resolve()
SAVED = SELF.name == 'runner.py' and (SELF.parent / 'plan.json').exists()
ROOT = SELF.parent if SAVED else None
CODE = ROOT / 'snapshot' if SAVED else SELF.parents[1]
sys.path[:0] = [str(CODE / 'src'), str(CODE / 'search-depth')]
import run_metrics_v2 as R
from ama.web_replicas import WebReplicas, actual_batch_hosts
from ama.web_gpu import handoff

METRICS = ['semantic_concentration', 'evidence_sufficiency', 'oracle_similarity']


def prepare(args):
    repo = CODE
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    root = (args.output or repo / 'runs/experiments' / ('medthink50_search_current_' + stamp)).resolve()
    root.mkdir(parents=True, exist_ok=False)
    configuration = R.read(repo / 'ama.json')
    pool = configuration['web_pool']
    assert len(pool['replicas']) == 6
    assert {r['base_url'] for r in pool['replicas']} == {f'http://127.0.0.1:{p}/v1' for p in (8000,8001,8002,8003,18000,18001)}
    source = R.DEFAULT_INPUT
    original_rows = R.read(source / 'inputs/cases.json')[:50]
    assert len(original_rows) == 50
    rows = []
    input_checks = {}
    for original in original_rows:
        row = json.loads(json.dumps(original))
        for entry in row['images'].values():
            old = source / entry['path']
            assert R.digest(old) == entry['sha256'], str(old)
            relative = Path('inputs/images') / row['id'] / old.name
            dest = root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(old, dest)
            entry['path'] = str(relative)
            input_checks[str(old)] = entry['sha256']
        rows.append(row)
    R.save(root / 'inputs/cases.json', rows)
    files = [*sorted((repo / 'src/ama').rglob('*.py')),
             *sorted((repo / 'search-depth').glob('*.py')),
             repo / 'scripts/connect_aistudio.sh', repo / 'scripts/connect_aistudio_a100.sh',
             repo / 'ama.json', SELF]
    for old in files:
        dest = root / 'snapshot' / old.relative_to(repo)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old, dest)
    shutil.copy2(SELF, root / 'runner.py')
    R.save(root / 'model_config.json', configuration)
    argv = ['--input-experiment', str(root), '--config', str(root / 'model_config.json'),
            '--metrics', *METRICS, '--depths', '1','2','3', '--limit','50','--repeats','1',
            '--candidates','8','--rollouts','1','--eval-samples','8', '--branch-workers','8',
            '--eval-workers','8', '--workers',str(args.workers),'--max-inflight',str(pool['max_inflight']),
            '--base-urls',*[r['base_url'] for r in pool['replicas']], '--tools','pubmed_search','analyze_images']
    plan, by_id = R.load_plan(R.parser().parse_args(argv))
    plan.update(runtime_repo=str(repo), root=str(root), web_pool=pool, argv=argv,
                protocol='current_web_search_20261026_two_tools_8x8',
                answer_parser_version=R.ANSWER_PARSER_VERSION,
                normalization='Current semantic soft support; evidence self-report; evaluator-only gold embedding cosine',
                endpoint_failover='Readiness every 10s; unhealthy excluded; healthy rejoin only on GPU-handoff-verified hosts',
                probe_samples=8, candidates=8, rollouts_per_candidate=1,
                note='50 cases x 3 metrics x depths 1/2/3 x one repeat = 450, not avg@8 trajectories. Eight samples are endpoint scoring probes.')
    if args.wait_for:
        plan['wait_for_completed_experiment'] = str(args.wait_for.resolve())
    if args.parent_study:
        plan['parent_study'] = str(args.parent_study.resolve())
        plan['revision_reason'] = 'Robust explicit-answer parser v3; previous partial run preserved separately; all nine groups use the same new parser.'
    R.save(root / 'plan.json', plan)
    validations = []
    class NoNetwork:
        pass
    for case_id in plan['case_ids']:
        row = by_id[case_id]
        paths = R.image_paths(root, row)
        history = R.build_history(row['case'], paths)
        env = R.Environment(NoNetwork(), paths, plan['tools'], history)
        assert {t['function']['name'] for t in env.definitions} == {'pubmed_search','analyze_images'}
        assert not any(t in json.dumps(history) for t in ['image_url','data:image'])
        R.save(root / f'inputs/initial/{case_id}.json', {'history':history, 'tools':env.definitions,
                'images':{k:{'path':str(p.relative_to(root)),'sha256':R.digest(p)} for k,p in paths.items()}})
        validations.append({'case_id':case_id,'image_count':len(paths),'tools':plan['tools']})
    R.save(root / 'input_validation.json', {'cases':validations,'matches_current_web_build_history':True,
           'direct_images':False,'reference_visibility':'evaluator_only','source_checksums':input_checks})
    checks = {str(p.relative_to(root)):R.digest(p) for p in root.rglob('*') if p.is_file()}
    R.save(root / 'manifest.json', {'created_at':R.now(),'files_sha256':checks,'previous_results_untouched':True})
    R.save(root / 'summary.json', R.summarize(plan, []))
    R.save(root / 'progress.json', {'status':'prepared','completed':0,'expected':450})
    (repo / 'runs/experiments/medthink_search_current_latest.txt').write_text(str(root)+'\n')
    print(json.dumps({'root':str(root),'jobs':450,'workers':args.workers,'endpoints':6,'max_inflight':pool['max_inflight']}),flush=True)


def load_environment(repo):
    for line in (repo / '.env').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            k,v = line.split('=',1)
            os.environ.setdefault(k.strip(),v.strip().strip('\"\''))
    R.configure_proxy('http://127.0.0.1:13678')


class BatchPool(WebReplicas):
    def __init__(self, repo, settings, stopped):
        super().__init__(repo,settings)
        self.stopped = stopped
    def reserve(self, cancel=None):
        return super().reserve(cancel=self.stopped)


def execute():
    plan = R.read(ROOT / 'plan.json')
    for name,checksum in R.read(ROOT / 'manifest.json')['files_sha256'].items():
        if R.digest(ROOT / name) != checksum:
            raise ValueError('Frozen file changed: '+name)
    repo = Path(plan['runtime_repo'])
    load_environment(repo)
    soft,hard=resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE,(min(8192,hard) if hard!=resource.RLIM_INFINITY else 8192,hard))
    rows = {r['id']:r for r in R.read(ROOT / 'inputs/cases.json')}
    stopped = threading.Event()
    signal.signal(signal.SIGTERM,lambda *a:stopped.set())
    signal.signal(signal.SIGINT,lambda *a:stopped.set())
    pool = BatchPool(repo,plan['web_pool'],stopped)
    with (ROOT / 'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        R.save(ROOT / 'worker.json', {'pid':os.getpid(),'started_at':R.now()})
        dependency=plan.get('wait_for_completed_experiment')
        if dependency:
            dependency=Path(dependency)
            while not (dependency/'exit.json').exists() or not (dependency/'gpu_restoration.json').exists():
                R.save(ROOT/'progress.json',{'status':'queued_after_knowledge_cards','updated_at':R.now(),
                       'completed':0,'expected':450,'waiting_for':str(dependency)})
                if stopped.wait(5):return 2
            if R.read(dependency/'exit.json').get('code')!=0 or R.read(dependency/'summary.json').get('completed')!=47:
                R.save(ROOT/'progress.json',{'status':'dependency_failed','completed':0,'expected':450,'waiting_for':str(dependency)})
                return 3
        preparation = pool.begin('medthink-current-batch')
        R.save(ROOT / 'gpu_preparation.json',preparation)
        try:
            trace = R.Trace(ROOT / 'preflight')
            from ama.tools import load_tools
            from ama import retrieval_state
            pubmed=next(t for t in load_tools(CODE / 'src/ama/medical_tools.py') if t.name=='pubmed_search')
            token=retrieval_state.event_path.set(ROOT / 'preflight/retrieval_events.jsonl')
            try:
                checked=pubmed.invoke(json.dumps({'query':'tuberculosis','retmax':1,'abstract':True}))
                checked_json=json.loads(checked.text)
                R.save(ROOT / 'preflight/pubmed_readiness.json',{'arguments':{'query':'tuberculosis','retmax':1,'abstract':True},'result':checked_json})
                if not isinstance(checked_json,list) or not checked_json:
                    raise RuntimeError('PubMed readiness failed; no experiment jobs dispatched')
            finally:
                retrieval_state.event_path.reset(token)
            embedding = R.EmbeddingCache(plan['embed_url'])
            vectors = embedding.vectors(['Current search evaluator readiness'],trace,'preflight')
            assert len(vectors[0]) == 384
            # Search uses exactly the same Environment/Provider/search functions as /search.
            results = [v for j in plan['jobs'] if (v:=R.saved_job(ROOT,j)) is not None]
            keys = {(r['case_id'],r['metric'],r['depth'],r['repeat']) for r in results}
            pending = [j for j in plan['jobs'] if (j['case_id'],j['metric'],j['depth'],j['repeat']) not in keys]
            configurations = [(m,d) for m in METRICS for d in [1,2,3]]
            pending.sort(key=lambda j:((configurations.index((j['metric'],j['depth']))-plan['case_ids'].index(j['case_id']))%9,plan['case_ids'].index(j['case_id'])))
            futures,offset = {},0
            with ThreadPoolExecutor(max_workers=plan['workers']) as executor:
                while futures or (offset<len(pending) and not stopped.is_set()):
                    while len(futures)<plan['workers'] and offset<len(pending) and not stopped.is_set():
                        job=pending[offset];offset+=1
                        futures[executor.submit(R.run_job,ROOT,job,plan,rows[job['case_id']],pool,embedding)]=job
                    if not futures:break
                    done,_=wait(futures,timeout=5,return_when=FIRST_COMPLETED)
                    for future in done:
                        job=futures.pop(future)
                        result=future.result();results.append(result)
                        R.save(ROOT / 'results.json',results)
                        R.save(ROOT / 'summary.json',R.summarize(plan,results))
                        print(json.dumps({**job,'stop':result['stop'],'completed':len(results),'expected':450}),flush=True)
                    R.save(ROOT / 'progress.json', {'status':'stopping' if stopped.is_set() else 'running',
                           'updated_at':R.now(),'completed':len(results),'expected':450,'active':list(futures.values()),
                           'replicas':pool.snapshot()})
            R.save(ROOT / 'results.json',results)
            R.save(ROOT / 'summary.json',R.summarize(plan,results))
            R.save(ROOT / 'progress.json', {'status':'completed' if len(results)==450 else 'stopped',
                   'updated_at':R.now(),'completed':len(results),'expected':450,'active':[],'replicas':pool.snapshot()})
            return 0 if len(results)==450 else 2
        finally:
            pool.stop_health_monitor()
            R.save(ROOT / 'pool_final.json',pool.snapshot())
            # Supervisor restores after this actual worker exits, respecting other UI tasks.


def finalize(plan):
    repo=Path(plan['runtime_repo'])
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        busy=[]
        for route in ['/api/sessions','/api/medthink/runs','/api/tool-tests','/api/search/runs','/api/medagentbench-search/search/runs']:
            with opener.open('http://127.0.0.1:7860'+route,timeout=5) as r: value=json.load(r)
            if value.get('active'):busy.append(route)
            if any(r.get('status') in {'running','preparing','cancelling','finishing'} for r in value.get('runs',[])):busy.append(route)
        if busy:return {'status':'skipped_actual_ui','routes':busy}
        commands=subprocess.check_output(['ps','-axo','command='],text=True).splitlines()
        hosts={r['host'] for r in plan['web_pool']['replicas']}
        blocked=actual_batch_hosts(commands,hosts)
        return {'status':'checked','hosts':{h:handoff(repo,'restore',host=h) for h in sorted(hosts-blocked)},'blocked':sorted(blocked)}
    except Exception as exc:return {'status':'uncertain','error':str(exc)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--wait-for',type=Path)
    ap.add_argument('--parent-study',type=Path)
    ap.add_argument('--launch',action='store_true')
    ap.add_argument('--supervise',action='store_true')
    ap.add_argument('--execute',action='store_true')
    args=ap.parse_args()
    if not SAVED:return prepare(args)
    if args.execute:return execute()
    plan=R.read(ROOT / 'plan.json');python=str(Path(plan['runtime_repo']) / '.venv/bin/python')
    if args.launch:
        if (ROOT / 'launch.json').exists():raise RuntimeError('Launch already recorded; inspect before resuming')
        with (ROOT / 'supervisor.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([python,str(SELF),'--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        keepawake=subprocess.Popen(['/usr/bin/caffeinate','-dimsu','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        R.save(ROOT / 'launch.json',{'supervisor_pid':child.pid,'caffeinate_pid':keepawake.pid,'time':R.now()})
        print(json.dumps({'root':str(ROOT),'supervisor_pid':child.pid,'caffeinate_pid':keepawake.pid}),flush=True)
    elif args.supervise:
        with (ROOT / 'runner.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([python,str(SELF),'--execute'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            signal.signal(signal.SIGTERM,lambda *a:child.send_signal(signal.SIGTERM) if child.poll() is None else None)
            code=child.wait()
        R.save(ROOT / 'exit.json',{'returncode':code,'time':R.now()})
        R.save(ROOT / 'gpu_restoration.json',finalize(plan))
    else:ap.error('Saved runner requires --launch or --execute')


if __name__=='__main__':
    sys.exit(main() or 0)
