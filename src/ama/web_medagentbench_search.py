"""MedAgentBench task-plan Search UI and read-only access to isolated batches."""
from __future__ import annotations
import copy
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys
import threading
import time
import zipfile

from .web_medagentbench import BenchRun,MedAgentBenchLab,TERMINAL,FHIR,save,now

METRICS={'answer_concentration':('方案一致性','task_plan_consistency_v1'),
         'evidence_sufficiency':('方案证据充分度','task_plan_evidence_sufficiency_v1'),
         'oracle_similarity':('官方 Oracle','official_task_pass_probability_v1')}


def modules(repo):
    directory=str(repo/'search-depth')
    if directory not in sys.path:sys.path.insert(0,directory)
    return importlib.import_module('block_search_v2'),importlib.import_module('medagentbench_search')


class WebTrace:
    def __init__(self,run,path):self.run,self.root=run,path;path.mkdir(parents=True,exist_ok=True)
    def emit(self,kind,**fields):
        if kind in {'checkpoint_started','checkpoint_selected'}:
            self.run.stage=f'{self.run.case_id} · 选择 {fields["checkpoint"]} · depth {self.run.config["depth"]}'
        if kind=='checkpoint_selected':self.run.round=fields['committed_steps']
        self.run.emit(kind,fields)


class WebProvider:
    def __init__(self,run,trace):
        self.run,self.trace,self.cancel=run,trace,run.stop
        self.lock=threading.Lock();self.calls=0
        self.gate=threading.BoundedSemaphore(run.config.get("max_inflight",16))
    def complete(self,history,tools=None,*,label,role='agent'):
        core,_=modules(self.run.lab.app.config_path.parent)
        if self.cancel.is_set():raise core.RequestBudgetExceeded('Search stopped by user')
        with self.lock:
            self.calls+=1;call=self.calls
            if call>self.run.config.get('max_api_calls',2000):raise core.RequestBudgetExceeded('Search model request budget reached')
        alias=self.run.config['model'];cfg=copy.deepcopy(self.run.lab.app.models[alias])
        model=self.run.lab.app.model_factory(alias,cfg,600)
        folder=self.trace.root/'provider'/f'call-{call:06d}';folder.mkdir(parents=True)
        def capture(request):
            attempt=request.get('attempt',1);file=folder/f'request-attempt-{attempt:02d}.json.gz'
            with gzip.open(file,'wt') as f:json.dump(request,f,ensure_ascii=False)
            data={'label':label,'role':role,'call':call,'attempt':attempt,'endpoint':request['endpoint'],
                  'request_path':str(file.relative_to(self.run.path))}
            self.trace.emit('model_request',**data)
            with self.run.lock:
                first=self.run.path/('initial_actor_request.json' if role=='agent' else 'initial_probe_request.json')
                if not first.exists():save(first,request)
        model.on_request=capture
        began=time.monotonic()
        try:
            while not self.gate.acquire(timeout=.2):
                if self.cancel.is_set():raise core.RequestBudgetExceeded('Search stopped by user')
            try:
                if self.cancel.is_set():raise core.RequestBudgetExceeded('Search stopped by user')
                message=model.complete(copy.deepcopy(history),tools=None)
            finally:self.gate.release()
            response={'message':message,'usage':model.last_usage,'finish_reason':model.last_finish_reason}
            save(folder/'response.json',response)
            self.trace.emit('model_response',label=label,role=role,call=call,**response,
                            duration_ms=int((time.monotonic()-began)*1000))
            if model.last_finish_reason in {'length','max_tokens'}:raise ValueError('Model output truncated; original preserved')
            return response
        except Exception as exc:
            self.trace.emit('model_error',label=label,role=role,call=call,error=f'{type(exc).__name__}: {exc}')
            raise


class SearchRun(BenchRun):
    def snapshot(self,full=False):
        result=super().snapshot(full)
        result['events']=[event_metadata(dict(e['data'],sequence=e['sequence'],time=e['time'],
                                              kind=e['type'],case_id=e['case_id'])) for e in self.events]
        return result
    def work(self,automatic):
        core,adapter=modules(self.lab.app.config_path.parent)
        pool,acquired=self.lab.app.replicas,False
        try:
            if not self.lab.health(True)['ready']:raise RuntimeError('FHIR service is not ready')
            if pool:
                acquired=True;self.stage='GPU 让位与模型连接'
                self.emit('gpu_preparation',pool.begin('medagentbench-search-'+self.id))
            while not self.stop.is_set() and self.status not in TERMINAL:
                case=self.lab.cases[self.case_id]
                reference=self.lab.fhir.get(f"Observation?patient={case['eval_MRN']}&code=K&_count=5000&_format=json")
                if not reference['ok']:raise RuntimeError('Official reference query failed')
                path=self.path/'search'/self.case_id;trace=WebTrace(self,path)
                save(path/'evaluator_reference.json',reference)
                scorer=adapter.OfficialEvaluator(case,self.path/'refsol.py',self.lab.fhir.base,reference)
                provider=WebProvider(self,trace)
                cfg=core.SearchConfig(metric=self.config['metric'],depth=self.config['depth'],
                    candidates=self.config['candidates'],rollouts=self.config.get('rollouts',1),eval_samples=self.config['eval_samples'],
                    max_steps=self.config['max_rounds'],branch_workers=8,eval_workers=8)
                self.stage=f'{self.case_id} · 起始状态评分';self.persist()
                env=adapter.BenchEnvironment(provider,FHIR(self.lab.fhir.base),self.messages,evaluator=scorer)
                result=core.search(env,cfg,assess_fn=adapter.PlanAssessment())
                self.messages=result['history'];self.round=result['steps']
                save(path/'result.json',result)
                if self.stop.is_set():break
                self.finish_case('finished',result['prediction'][7:-1]) if result['stop']=='final_answer' else self.finish_case(result['stop'])
                self.persist()
        except Exception as exc:
            self.emit('error',{'type':type(exc).__name__,'message':str(exc)})
            self.status,self.stage='failed',str(exc)
        finally:
            if self.stop.is_set():self.status,self.stage='cancelled','已停止；原始记录保留'
            if self.status in TERMINAL:self.finished_at=now()
            if acquired:
                try:self.emit('gpu_restoration',pool.end('medagentbench-search-'+self.id))
                except Exception as exc:self.emit('gpu_restoration',{'error':str(exc)})
            self.busy=False;self.persist()


class MedBenchSearchLab(MedAgentBenchLab):
    def __init__(self,app):
        super().__init__(app)
        self.root=app.runs_root/'medagentbench-search';self.root.mkdir(exist_ok=True)
        self.experiments=app.config_path.parent/'runs/experiments'
    def config(self):
        value=super().config()
        value.update(metrics=[{'id':k,'label':v[0],'definition':v[1]} for k,v in METRICS.items()],
            search_defaults={'metric':'answer_concentration','depth':1,'candidates':8,'eval_samples':8,'max_rounds':8},
            supported_tasks=['task9'],max_inflight=self.app.replicas.limit if self.app.replicas else 1,
            note='Task9 完整任务方案；关键数值和医嘱严格匹配。评分方案不执行。Oracle 使用官方规则。')
        return value
    def start(self,payload):
        ids=payload.get('case_ids') or [payload.get('case_id','task9_1')]
        if not isinstance(ids,list) or not 1<=len(ids)<=30 or len(set(ids))!=len(ids) or any(k not in self.cases or not k.startswith('task9_') for k in ids):
            raise ValueError('当前完整方案 Search 仅支持 Task9 的 30 例；其他任务可在 plain Agent 页运行')
        metric=payload.get('metric','answer_concentration');depth=payload.get('depth',1)
        candidates=payload.get('candidates',8);samples=payload.get('eval_samples',8);rounds=payload.get('max_rounds',8)
        if metric not in METRICS or type(depth)is not int or depth not in (0,1,2,3):raise ValueError('无效 metric 或 depth')
        rollouts=payload.get('rollouts',1);inflight=payload.get('max_inflight',self.app.replicas.limit if self.app.replicas else 16);budget=payload.get('max_api_calls',2000)
        if any(type(v)is not int for v in [candidates,samples,rounds,rollouts,inflight,budget]) or not(1<=candidates<=16 and 1<=samples<=16 and 1<=rounds<=32 and 1<=rollouts<=4 and 1<=inflight<=32 and 1<=budget<=20000) or (depth>0 and metric=='answer_concentration' and samples<2):
            raise ValueError('无效候选、采样、路径数或预算；一致性至少需要2个评分样本')
        model=payload.get('model',next(iter(self.app.models)));instruction=payload.get('instruction','')
        if model not in self.app.models or not isinstance(instruction,str) or len(instruction)>10000:raise ValueError('无效模型或指令')
        with self.lock:
            if any(r.status not in TERMINAL for r in self.runs.values()):raise ValueError('请先停止或完成当前手工搜索')
            run=SearchRun(self,{'case_ids':ids,'metric':metric,'depth':depth,'candidates':candidates,
                'eval_samples':samples,'max_rounds':rounds,'model':model,'instruction':instruction,
                'rollouts':rollouts,'max_inflight':inflight,'max_api_calls':budget,
                'algorithm':'block_search','metric_definition':METRICS[metric][1]})
            run.modified = run.modified or candidates != 8 or samples != 8 or rollouts != 1
            source_files=['search-depth/block_search_v2.py','search-depth/medagentbench_search.py',
                          'src/ama/web_medagentbench_search.py','src/ama/model.py','src/ama/web_replicas.py']
            hashes={}
            for relative in source_files:
                original=self.app.config_path.parent/relative
                target=run.path/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(original.read_bytes());hashes[relative]=hashlib.sha256(target.read_bytes()).hexdigest()
            save(run.path/'search_source_sha256.json',hashes)
            self.runs[run.id]=run
        return run.dispatch(True)
    def control(self,key,payload):
        if payload.get('action')!='stop':raise ValueError('Search 按完整候选块自动执行，可停止并保留记录')
        return super().control(key,payload)
    def detail(self,key,sequence):
        result=super().detail(key,sequence)
        if result['type']=='model_request' and result['data'].get('request_path'):
            with gzip.open(self.path(key)/result['data']['request_path'],'rt') as f:
                result['data']['request']=json.load(f)
        return result
    def export(self,key):
        folder=self.path(key);target=self.root/(key+'.zip')
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
            for file in folder.rglob('*'):
                if file.is_file() and file.suffix!='.tmp':z.write(file,file.relative_to(folder))
        return target.read_bytes()
    def batches(self):
        rows=[]
        for path in sorted(self.experiments.glob('medagentbench_task9_search_*/summary.json'),reverse=True)[:20]:
            try:
                summary=json.loads(path.read_text());rows.append({'id':path.parent.name,'summary':summary})
            except (OSError,ValueError):pass
        return rows
    def batch_path(self,key):
        if not re.fullmatch(r'medagentbench_task9_search_\d{8}_\d{6}',key):raise ValueError('无效实验ID')
        path=self.experiments/key
        if not(path/'plan.json').is_file():raise ValueError('实验不存在')
        return path
    def batch(self,key):
        path=self.batch_path(key)
        return {'id':key,'summary':json.loads((path/'summary.json').read_text()),
                'plan':json.loads((path/'plan.json').read_text()),'run_dir':str(path)}
    def job(self,key,metric,depth,case_id,sequence=None):
        path=self.batch_path(key)
        if metric not in METRICS or depth not in (1,2,3) or not re.fullmatch(r'task9_(?:[1-9]|[12]\d|30)',case_id):
            raise ValueError('无效搜索任务')
        job=path/'jobs'/metric/f'depth-{depth}'/case_id/'repeat-01'
        events=[]
        if (job/'trace.jsonl').is_file():
            with (job/'trace.jsonl').open() as f:
                for line in f:
                    try:e=json.loads(line)
                    except ValueError:continue
                    if sequence is not None:
                        if e['sequence']!=sequence:continue
                        if e['kind']=='model_request':
                            with gzip.open(job/e['request_path'],'rt') as req:e['request']=json.load(req)
                        return e
                    events.append(e)
        if sequence is not None:raise ValueError('事件不存在')
        # Metadata is enough to draw the tree; full reasoning and FHIR results are
        # fetched on selection instead of retransmitting them on every poll.
        metadata=[event_metadata(e) for e in events]
        return {'case_id':case_id,'metric':metric,'depth':depth,'run_dir':str(job),'events':metadata,
                'summary':json.loads((job/'summary.json').read_text()) if (job/'summary.json').is_file() else None}


def event_metadata(event):
    keys={'sequence','time','kind','case_id','label','step','terminal','prediction','checkpoint','horizon',
          'committed_steps','selected','selected_score','previous_score','signed_gain','score',
          'valid_samples','invalid_samples','metric_definition','candidate_endpoints','error','role','method','ok'}
    item={k:v for k,v in event.items() if k in keys}
    if event.get('kind') == 'model_response' and event.get('role') == 'agent':
        content=(event.get('message',{}).get('content') or '').strip().replace('```tool_code','').replace('```','').strip()
        item['action_summary']=action_summary(content)
    elif event.get('kind') == 'tool_result':
        item['action_summary']=action_summary(event.get('method','')+' '+event.get('url',''))
    if 'candidate_endpoints' in item:
        item['candidate_endpoints']=[{k:v for k,v in c.items() if k!='evaluation'}|
            {'evaluation':{k:v for k,v in c['evaluation'].items() if k in {
                'score','usable','valid_samples','invalid_samples','metric_definition'}}}
            for c in item['candidate_endpoints']]
    return item


def action_summary(content):
    first=content.splitlines()[0] if content.splitlines() else ''
    if first.startswith('FINISH'):return 'FINISH'
    for method in ('GET','POST'):
        if first.startswith(method+' '):
            from urllib.parse import urlsplit
            resource=urlsplit(first[len(method)+1:]).path.rstrip('/').rsplit('/',1)[-1]
            return method+' '+resource
    return first[:90] or '(No action body)'
