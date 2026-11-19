"""Bounded, transparent case-study selection using the real /search HTTP endpoint."""
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
import argparse, copy, fcntl, hashlib, json, os, signal, subprocess, sys, time, urllib.error, urllib.request

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'scripts')]
import medthink_llm_judge as J
from export_search_snapshot import export_snapshot

ACTIVE = {'preparing', 'running', 'finishing', 'cancelling'}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STOP = False
PRIMARY_API = 'http://127.0.0.1:7860'

def now(): return datetime.now().astimezone().isoformat()
def save(path, value): J.save(path, value)
def api(path, payload=None, *, base=None):
    req = urllib.request.Request((base or PRIMARY_API)+path,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={'Content-Type':'application/json'})
    with OPENER.open(req, timeout=60) as response: return json.load(response)

class JudgePool:
    counter = 0
    @contextmanager
    def reserve(self):
        endpoint = None
        for n in range(4):
            base=f'http://127.0.0.1:{8000+(self.counter+n)%4}/v1'
            try:
                with OPENER.open(base+'/models',timeout=4) as response: json.load(response)
                self.counter=(self.counter+n+1)%4
                endpoint = base
                break
            except (OSError,ValueError): pass
        if endpoint is None:
            raise RuntimeError('No healthy H20 endpoint for diagnosis judge')
        yield endpoint

def wait_run(root, report, condition):
    origin=report.get('_case_study_api_base','http://127.0.0.1:7860')
    while True:
        value=api('/api/search/runs/'+report['id']+'?after=0&limit=1',base=origin)['report']
        save(root/'progress.json',{'status':'running','updated_at':now(),'run_id':value['id'],
            'case_id':value['case_id'],'condition':condition,'run_status':value['status'],
            'model_requests':value.get('model_requests'),'selected_cases':selected})
        if value['status'] not in ACTIVE: return value
        if STOP: raise InterruptedError('Case-study controller stopped; existing UI run preserved')
        time.sleep(5)

def judge(root, report, case):
    if report['status']!='completed' or report.get('stop')!='final_answer':
        return {'status':'original_failure','score':0,'label':None}
    context={'imaging_findings':case.get('imaging_findings',''),
             'discussion':report['reference'].get('discussion','')}
    data={'QUESTION':report['config']['question'],'CLINICAL_HISTORY':case['clinical_history'],
          'REFERENCE_DIAGNOSIS':report['reference']['correct_answer_text'],
          'REFERENCE_CONTEXT':context,'CANDIDATE_DIAGNOSIS':report['prediction']}
    payload={**J.GENERATION,'messages':[{'role':'system','content':J.SYSTEM},
             {'role':'user','content':json.dumps(data,ensure_ascii=False)}]}
    return J.judge_job(root,{'id':report['id'],'payload':payload},JudgePool(),OPENER)

def execute(root):
    global selected, PRIMARY_API
    plan=json.loads((root/'plan.json').read_text());desktop=Path(plan['desktop']);selected=[]
    PRIMARY_API=plan.get('api_base',PRIMARY_API)
    first=json.loads((root/'first_run.json').read_text())
    prior=json.loads((root/'case_results.json').read_text()) if (root/'case_results.json').exists() else []
    selected=[v['case_id'] for v in prior if v.get('selected')]
    completed={v['case_id']:v for v in prior}
    for number in plan['candidate_case_numbers']:
        cid=f'medthink-test-{number:06d}'
        if cid in completed: continue
        if STOP or len(selected)>=plan['target_selected_cases']:break
        case=api('/api/medthink/cases/'+cid);folder=root/'cases'/cid;folder.mkdir(parents=True,exist_ok=True)
        records=[]
        order=plan.get('case_condition_order',{}).get(cid)
        conditions=sorted(plan['conditions'],key=lambda c:order.index(c['name'])) if order else plan['conditions']
        for index,condition in enumerate(conditions):
            record_path=folder/(condition['name']+'.json')
            if record_path.exists():
                record=json.loads(record_path.read_text());records.append(record)
            else:
                launch_path=folder/(condition['name']+'_launch.json')
                if launch_path.exists():
                    # Resume the exact saved UI run, including an unfinished run.
                    report=json.loads(launch_path.read_text())
                elif index==0 and cid==first['case_id']:report=first
                else:
                    while api('/api/search/runs').get('active'):
                        if STOP:raise InterruptedError('Controller stopped while waiting for UI')
                        time.sleep(5)
                    payload={**plan['ui_defaults'],**condition,'case_id':cid,'model':'qwen35-pool',
                             'max_inflight':plan.get('request_concurrency',8)}
                    payload.pop('name',None)
                    save(folder/(condition['name']+'_request.json'),payload)
                    known_ids={v['id'] for v in api('/api/search/runs')['runs']}
                    try: report=api('/api/search/runs',payload)
                    except (OSError,ValueError):
                        # Recover an uncertain POST outcome without launching a duplicate.
                        listing=api('/api/search/runs');match=[v for v in listing['runs'] if v['id'] not in known_ids and v['case_id']==cid and v['depth']==condition['depth'] and v['metric']==condition['metric']]
                        if len(match)!=1:raise
                        report=api('/api/search/runs/'+match[0]['id']+'?after=0&limit=1')['report']
                    report['_case_study_api_base']=PRIMARY_API
                    save(launch_path,report)
                origin=report.get('_case_study_api_base','http://127.0.0.1:7860')
                report=wait_run(root,report,condition['name'])
                verdict=judge(root,report,case)
                record={'condition':condition,'report':report,'judge':verdict,'api_base':origin}
                save(record_path,record);records.append(record)
                print(json.dumps({'case':cid,'condition':condition['name'],'prediction':report.get('prediction'),
                                  'judge':verdict.get('label'),'score':verdict.get('score')},ensure_ascii=False),flush=True)
            baseline=records[0]
            if index==0 and (baseline['judge']['status']!='judged' or baseline['judge']['score']!=0 or baseline['report']['status']!='completed'):
                break
            scores={v['condition']['name']:v['judge'].get('score') for v in records}
            if all(n in scores for n in ['02_semantic_d2','04_evidence_d2']) and not any(scores[n]==1 for n in ['02_semantic_d2','04_evidence_d2']):
                break
        byname={v['condition']['name']:v for v in records}
        is_selected=(len(records)==7 and records[0]['judge']['status']=='judged' and records[0]['judge']['score']==0
             and any(byname[n]['judge'].get('score')==1 for n in ['02_semantic_d2','04_evidence_d2'])
             and byname['06_oracle_d2']['judge'].get('score')==1)
        preferred=is_selected and any(byname[a]['judge'].get('score')==0 and byname[b]['judge'].get('score')==1
                           for a,b in [('01_semantic_d1','02_semantic_d2'),('03_evidence_d1','04_evidence_d2')])
        exported=[]
        if is_selected:
            target=desktop/f'case_{number:03d}';target.mkdir(exist_ok=True)
            for v in records:
                exported.append(export_snapshot(v['report']['run_dir'],target/(v['condition']['name']+'.html'),v['judge'],
                  '按结局筛选的展示性case study，不是总体实验成绩；Oracle使用标准诊断选路',api_base=v.get('api_base','http://127.0.0.1:7860')))
            save(target/'results.json',{'case_id':cid,'selected':True,'depth2_improvement':bool(preferred),
                    'all_seven_results':[{'condition':v['condition'],'prediction':v['report'].get('prediction'),
                      'f1':v['report'].get('f1'),'judge':v['judge'],'run_id':v['report']['id']} for v in records],
                    'exports':exported,'selection_rule':plan['selection']})
            (target/'README.txt').write_text('展示性case study：从候选病例按结局筛选，不作为总体实验成绩。\n7个HTML均为/search真实运行的自包含只读重放，保留全部实际分支/工具/推理/输入。\n所有未入选病例原始结果也保存在：'+str(root)+'\n')
            assert len(list(target.glob('*.html')))==7
            selected.append(cid)
        row={'case_id':cid,'selected':bool(is_selected),'depth2_improvement':bool(preferred),'records':records,'exports':exported}
        prior.append(row);save(root/'case_results.json',prior)
        save(root/'progress.json',{'status':'case_finished','updated_at':now(),'case_id':cid,'selected_cases':selected,'processed_cases':len(prior)})
    save(root/'progress.json',{'status':'stopped' if STOP else 'completed','updated_at':now(),
        'processed_cases':len(prior),'selected_cases':selected,'target_selected_cases':plan['target_selected_cases'],
        'conclusion':'No candidate satisfying the predeclared display criteria was found.' if not selected else 'Selected illustrative cases; see all attempted cases in case_results.json.'})
    (desktop/'README.txt').write_text('MedThinkVQA Search展示性case study\n每个入选病例目录含7份真实运行HTML；未入选结果不放在桌面，原始记录保留。\n完整尝试记录：'+str(root)+'\n当前入选：'+str(selected)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args()
    lock=(args.root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,lambda *_:globals().__setitem__('STOP',True))
    save(args.root/'controller.json',{'pid':os.getpid(),'started_at':now(),'script':str(Path(__file__).resolve())})
    try:
        execute(args.root)
        from validate_search_case_studies import validate
        node=Path('/Users/rongcanpei/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node')
        validation=validate(args.root, str(node) if node.exists() else None)
        save(args.root/'completion.json',{'finished_at':now(),'archive_validation':validation})
    except Exception as exc:
        save(args.root/'controller_error.json',{'time':now(),'type':type(exc).__name__,'error':str(exc)})
        raise
