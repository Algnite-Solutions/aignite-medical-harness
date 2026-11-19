"""Target-disease self-knowledge cards in ordinary Agent diagnosis; no search."""
import argparse,copy,fcntl,gzip,hashlib,importlib.util,json,os,resource,shutil,signal,subprocess,sys,threading,time,urllib.request
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

SELF=Path(__file__).resolve()
SAVED=SELF.name=='runner.py' and (SELF.parent/'plan.json').exists()
ROOT=SELF.parent if SAVED else None
CODE=ROOT/'snapshot' if SAVED else SELF.parents[1]
sys.path[:0]=[str(CODE/'src'),str(CODE/'search-depth'),str(CODE/'scripts')]
import run_metrics_v2 as R
import medthink_llm_judge as J
from ama.web_replicas import WebReplicas
from medthink_search_current import load_environment,finalize,BatchPool

def inject_card(history,disease,content):
    history=copy.deepcopy(history)
    history[1]['content']+='\n\nBackground disease knowledge card:\nDisease: '+disease+'\n'+content.strip()+(
        '\n\nThis card is general background knowledge, not a patient observation or a confirmed diagnosis. '
        'Evaluate whether it fits the case. Use the available tools as needed and distinguish actual case evidence from general disease features.')
    return history

def prepare():
    repo=CODE
    source=Path((repo/'runs/analyses/medthink_badcase_knowledge_latest.txt').read_text().strip())
    old=Path((repo/'runs/experiments/medthink_search_current_latest.txt').read_text().strip())
    base=R.DEFAULT_INPUT
    selected=R.read(source/'cases.json')
    rows={r['id']:r for r in R.read(base/'inputs/cases.json')}
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    root=repo/'runs/experiments'/('medthink47_target_knowledge_card_'+stamp);root.mkdir()
    inputs={};checks={}
    for item in selected:
        cid=item['case_id'];probe=source/'probes'/cid/'result.json';value=R.read(probe)
        content=value['message']['content']
        assert isinstance(content,str) and content.strip()
        row=copy.deepcopy(rows[cid]);row['card']={'disease':item['disease'],'content':content,
            'source':str(probe),'source_sha256':R.digest(probe),'origin':'previous independent name-only model response; final content only; not fact-corrected'}
        row['baseline']=item['baseline']
        for entry in row['images'].values():
            path=base/entry['path'];assert R.digest(path)==entry['sha256']
            dest=Path('inputs/images')/cid/path.name;(root/dest).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,root/dest);entry['path']=str(dest)
        checks[str(probe)]=R.digest(probe);inputs[cid]=row
    assert len(inputs)==47
    R.save(root/'inputs/cases.json',inputs)
    files=[*sorted((repo/'src/ama').rglob('*.py')),*sorted((repo/'search-depth').glob('*.py')),
           repo/'scripts/medthink_search_current.py',repo/'scripts/medthink_llm_judge.py',SELF]
    for p in files:
        dest=root/'snapshot'/p.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
    shutil.copy2(SELF,root/'runner.py')
    cfg=R.read(repo/'ama.json')
    plan={'created_at':R.now(),'root':str(root),'runtime_repo':str(repo),'case_ids':list(inputs),'expected':47,
          'workers':24,'web_pool':cfg['web_pool'],'model_config':cfg['models']['qwen35'],
          'tools':['pubmed_search','analyze_images'],'depth':0,'max_steps':32,'max_calls':2000,
          'system':R.SYSTEM,'question':R.QUESTION,'answer_parser_version':R.ANSWER_PARSER_VERSION,
          'card_source':str(source),'card_policy':'Only target-disease card, verbatim prior model final response. No distractor cards. Gold-name-conditioned, not a label-blind evaluation.',
          'image_delivery':'tool_only','prompt_card_placement':'appended to first user message after case and image IDs',
          'paused_search':str(old),'paused_search_worker':R.read(old/'worker.json')['pid'],
          'judge_version':J.VERSION,'judge_blinded_to_card':True,'reference_discussion_not_in_agent':True,
          'baseline_comparison':'Existing per-case avg@8 retained as descriptive reference, not matched two-tool no-card control.',
          'continue_8x8':'Paused search stays stopped during this experiment; preserved for continuation afterward.'}
    R.save(root/'plan.json',plan);R.save(root/'source_checksums.json',checks)
    for cid,row in inputs.items():
        paths=R.image_paths(root,row);history=inject_card(R.build_history(row['case'],paths),row['card']['disease'],row['card']['content'])
        assert row['card']['content'] in history[1]['content']
        assert row['card']['disease'] in history[1]['content']
        R.save(root/f'inputs/initial/{cid}.json',{'history':history,'card':row['card'],
             'tools':plan['tools'],'gold_label_cued':True,'direct_images':False})
    R.save(root/'manifest.json',{'files_sha256':{str(p.relative_to(root)):R.digest(p) for p in root.rglob('*') if p.is_file()},'original_sources_unchanged':True})
    R.save(root/'progress.json',{'status':'prepared','completed':0,'expected':47})
    (repo/'runs/experiments/medthink_knowledge_card_latest.txt').write_text(str(root)+'\n')
    print(json.dumps({'root':str(root),'cases':47,'workers':24,'card_policy':plan['card_policy']}),flush=True)

def run_one(cid,row,plan,pool):
    folder=ROOT/'cases'/cid;trace=R.Trace(folder)
    paths=R.image_paths(ROOT,row)
    history=inject_card(R.build_history(row['case'],paths),row['card']['disease'],row['card']['content'])
    provider=R.Provider('qwen35-pool',plan['model_config'],pool.endpoints,trace,pool=pool,max_calls=plan['max_calls'],timeout=600)
    environment=R.Environment(provider,paths,plan['tools'],history)
    R.save(folder/'initial_input.json',{'history':history,'tools':environment.definitions,'card':row['card'],
           'image_delivery':'tool_only','images':{k:{'path':str(v),'sha256':R.digest(v)} for k,v in paths.items()}})
    outcome=R.search(environment,R.SearchConfig(metric='semantic_concentration',depth=0,max_steps=32))
    result={'case_id':cid,**outcome,'reference':row['reference']['correct_answer_text'],
            'f1':R.token_f1(outcome.get('prediction'),row['reference']['correct_answer_text']) if outcome['stop']=='final_answer' else 0,
            'card_source_sha256':row['card']['source_sha256'],'model_requests':provider.calls,'usage':dict(provider.usage),
            'finished_at':R.now(),'baseline':{k:{key:value for key,value in v.items() if key!='outputs'} for k,v in row['baseline'].items()}}
    R.save(folder/'result.json',result);(folder/'result.sha256').write_text(R.digest(folder/'result.json')+'\n')
    if outcome['stop']=='final_answer':
        context={'imaging_findings':row['case'].get('imaging_findings',''),'discussion':row['reference'].get('discussion','')}
        data={'QUESTION':row['case']['question'],'CLINICAL_HISTORY':row['case']['clinical_history'],
              'REFERENCE_DIAGNOSIS':result['reference'],'REFERENCE_CONTEXT':context,'CANDIDATE_DIAGNOSIS':result['prediction']}
        payload={**J.GENERATION,'messages':[{'role':'system','content':J.SYSTEM},{'role':'user','content':json.dumps(data,ensure_ascii=False)}]}
        job={'id':cid,'payload':payload,'reference_context':json.dumps(context,ensure_ascii=False)}
        class JudgePool:
            @contextmanager
            def reserve(self):
                with pool.reserve() as i:yield pool.endpoints[i]
        verdict=J.judge_job(ROOT,job,JudgePool(),urllib.request.build_opener(urllib.request.ProxyHandler({})))
    else:verdict={'status':'original_failure','score':0,'label':None}
    combined={**result,'judge':verdict,'score':verdict['score']}
    R.save(folder/'evaluated_result.json',combined)
    R.save(folder/'checksums.json',{str(p.relative_to(folder)):R.digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='checksums.json'})
    return combined

def execute():
    plan=R.read(ROOT/'plan.json');repo=Path(plan['runtime_repo']);load_environment(repo)
    for p,s in R.read(ROOT/'manifest.json')['files_sha256'].items():assert R.digest(ROOT/p)==s,p
    _,hard=resource.getrlimit(resource.RLIMIT_NOFILE);resource.setrlimit(resource.RLIMIT_NOFILE,(8192 if hard==resource.RLIM_INFINITY else min(8192,hard),hard))
    stopped=threading.Event()
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *a:stopped.set())
    old=Path(plan['paused_search'])
    R.save(ROOT/'worker.json',{'pid':os.getpid(),'started_at':R.now()})
    # No competing model requests until the deliberately stopped search has drained.
    for _ in range(360):
        if (old/'exit.json').exists():break
        if stopped.wait(2):return 2
        R.save(ROOT/'progress.json',{'status':'waiting_for_paused_search_to_drain','completed':0,'expected':47})
    else:raise RuntimeError('Paused search has not drained; no card inference dispatched')
    prior=R.read(old/'results.json')
    interrupted=[r for r in prior if r.get('stop')=='request_budget' and 'stopped by user' in (r.get('error') or '').lower()]
    R.save(old/'pause_preservation_ledger.json',{'time':R.now(),'preserved_results':len(prior),
       'valid_final_answers':sum(r['stop']=='final_answer' for r in prior),'interrupted_case_keys':[
        {k:r[k] for k in ['case_id','metric','depth','repeat','attempt_path']} for r in interrupted],
       'interrupted_are_not_completed_scientific_failures':True,'resume_requires_separate_attempt_or_checkpoint_revision':True})
    pool=BatchPool(repo,plan['web_pool'],stopped)
    R.save(ROOT/'gpu_preparation.json',pool.begin('target-knowledge-cards'))
    inputs=R.read(ROOT/'inputs/cases.json');results=[]
    try:
        with ThreadPoolExecutor(max_workers=plan['workers']) as executor:
            futures={executor.submit(run_one,cid,row,plan,pool):cid for cid,row in inputs.items()}
            while futures:
                done,_=wait(futures,timeout=3,return_when=FIRST_COMPLETED)
                for future in done:
                    cid=futures.pop(future)
                    try:result=future.result()
                    except Exception as exc:
                        result={'case_id':cid,'stop':'error','error':str(exc),'score':0,'f1':0,'judge':{'status':'execution_failed','score':0}}
                        R.save(ROOT/'cases'/cid/'execution_error.json',result)
                    results.append(result);R.save(ROOT/'results.json',results)
                    print(json.dumps({'case_id':cid,'stop':result['stop'],'score':result['score'],'completed':len(results),'expected':47}),flush=True)
                summary={'status':'completed' if len(results)==47 else 'running','updated_at':R.now(),'completed':len(results),'expected':47,
                    'qwen_accepted':sum(r['score'] for r in results),'acceptance_rate':sum(r['score'] for r in results)/47 if len(results)==47 else None,
                    'acceptance_rate_completed':sum(r['score'] for r in results)/len(results) if results else None,
                    'mean_f1':sum(r['f1'] for r in results)/47 if len(results)==47 else None,
                    'failed_trajectories':sum(r['stop']!='final_answer' for r in results),'judge_failures':sum(r['judge']['status']=='judge_failed' for r in results),
                    'gold_disease_name_provided':True,'card_source':'verbatim prior model final answer, uncorrected',
                    'comparison_is_descriptive_not_causal':True}
                R.save(ROOT/'summary.json',summary)
                R.save(ROOT/'progress.json',{**summary,'active_case_ids':list(futures.values()),'replicas':pool.snapshot()})
        return 0
    finally:pool.stop_health_monitor()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--launch',action='store_true');parser.add_argument('--execute',action='store_true');parser.add_argument('--supervise',action='store_true');args=parser.parse_args()
    if args.prepare:return prepare()
    if not SAVED:parser.error('Run saved runner after preparing')
    if args.execute:return execute()
    plan=R.read(ROOT/'plan.json');python=str(Path(plan['runtime_repo'])/'.venv/bin/python')
    if args.launch:
        with (ROOT/'supervisor.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([python,str(SELF),'--supervise'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        awake=subprocess.Popen(['/usr/bin/caffeinate','-dimsu','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        R.save(ROOT/'launch.json',{'pid':child.pid,'caffeinate_pid':awake.pid,'time':R.now()});print(json.dumps({'root':str(ROOT),'pid':child.pid}),flush=True)
    elif args.supervise:
        with (ROOT/'runner.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([python,str(SELF),'--execute'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            code=child.wait()
        R.save(ROOT/'exit.json',{'code':code,'time':R.now()});R.save(ROOT/'gpu_restoration.json',finalize({'runtime_repo':plan['runtime_repo'],'web_pool':plan['web_pool']}))

if __name__=='__main__':sys.exit(main() or 0)
