"""Adapt task-plan records to the existing Search page's view contract.

Only presentation is normalized. The original batch traces remain read-only.
"""
from __future__ import annotations
import copy
import gzip
import hashlib
import io
import json
import re
import zipfile

from .web_search import event_summary
from .web_medagentbench_search import METRICS, action_summary

DESCRIPTIONS = {
    'answer_concentration': '独立生成完整任务方案，比较最终返回值、条件判断和全部医嘱的一致性；患者、数值、药物、剂量等关键字段严格匹配。非终态取最大方案频率，终态评估对实际执行方案的支持。',
    'evidence_sufficiency': '独立生成完整任务方案，并自评当前已获得的证据能否支持该方案，取 0–10 分均值。方案仅用于评分，不执行、不写回 Agent 历史。',
    'oracle_similarity': '使用原仓库官方任务规则评价动作和最终返回值。非终态评估独立采样的完整方案通过率；终态直接评分实际执行历史与 FINISH，不替换答案。',
}


def plan_label(signature):
    try:
        p=json.loads(signature)
        return f"{p.get('decision', '?')} · FINISH({json.dumps(p.get('final_answer'),ensure_ascii=False)}) · {len(p.get('actions',[]))} POST · #{hashlib.sha256(signature.encode()).hexdigest()[:8]}"
    except (ValueError,TypeError):
        return str(signature)


def sample_view(value):
    p=value.get('plan') or {}
    grade=value.get('official_grade')
    return {'answer':json.dumps(p,ensure_ascii=False), 'error':p.get('error'),
            'evidence_sufficiency':p.get('evidence_sufficiency'),
            'oracle_similarity':int(grade['success']) if grade and grade.get('success') is not None else None,
            'task_plan':p, 'official_grade':grade}


def evaluation_view(value, full=False):
    v=copy.deepcopy(value)
    v['answer_counts']={plan_label(k):n for k,n in v.pop('plan_counts',{}).items()}
    if v['answer_counts']:v['dominant_answer']=max(v['answer_counts'],key=v['answer_counts'].get)
    elif v.get('actual_terminal_grade'):v['dominant_answer']='实际 FINISH · 官方通过' if v['actual_terminal_grade'].get('success') else '实际 FINISH · 官方未通过'
    if full:
        v['samples']=[sample_view(s) for s in v.get('samples',[])]
        if v.get('actual_terminal_grade'):
            v['samples']=[{'answer':v.get('terminal_answer'),'oracle_similarity':v['score'],'error':None}]
    else:v.pop('samples',None)
    v.pop('terminal_signature',None)
    return v


def event_view(raw, full=False):
    e=copy.deepcopy(raw)
    if 'type' in e:
        e={**e.get('data',{}), **{k:e[k] for k in ('sequence','time','case_id') if k in e}, 'kind':e['type']}
    kind=e['kind']
    if kind=='metric_sample':
        e['sample']=sample_view(e)
        e['normalized_answer']=plan_label(e['signature']) if e.get('signature') else ''
    elif kind=='metric_evaluation':
        e=evaluation_view(e,full)
    elif kind=='checkpoint_started':e['previous_evaluation']=evaluation_view(e.get('previous_evaluation',{}))
    elif kind=='checkpoint_selected':
        e['candidate_endpoints']=[{**r,'evaluation':evaluation_view(r['evaluation'])} for r in e['candidate_endpoints']]
    elif kind=='tool_result':
        # The upstream protocol places a single GET/POST in model text rather
        # than OpenAI tool_calls. Expose its genuine HTTP/simulation result.
        e['content']=json.dumps({k:v for k,v in e.items() if k not in ('sequence','time','kind','label')},ensure_ascii=False,indent=2)
        e['status']='ok' if e.get('ok') else 'error'
        e['metadata']={'simulated':e.get('simulated',False),'method':e.get('method'),'url':e.get('url')}
    if full:return e
    result=event_summary(e)
    if kind=='model_response' and e.get('role')=='agent':
        content=(e.get('message',{}).get('content') or '').strip().replace('```tool_code','').replace('```','').strip()
        result['action_summary']=action_summary(content)
    if kind=='tool_result':result['action_summary']=action_summary(e.get('method','GET')+' '+e.get('url',''))
    return result


class SearchView:
    def __init__(self,lab):self.lab=lab
    def config(self):
        lab=self.lab;cfg=lab.config();pool=lab.app.get_config().get('replica_pool')
        return {'metrics':[{'id':k,'label':v[0],'description':DESCRIPTIONS[k],
                            'range':[0,10] if k=='evidence_sufficiency' else [0,1]} for k,v in METRICS.items()],
                'models':cfg['models'],'replica_pool':pool,
                'defaults':{'metric':'answer_concentration','depth':1,'candidates':8,'rollouts':1,
                    'eval_samples':8,'max_steps':8,'max_inflight':cfg['max_inflight'],'max_api_calls':2000,
                    'semantic_similarity_floor':.8,'system':'No system message. The pinned official instructions and tool definitions are included in the first user message.',
                    'question':'','instruction':'','tools':[t['name'] for t in lab.tools]}}
    def cases(self,key=None):
        if key is None:
            rows=[self.cases(k) for k in self.lab.cases if k.startswith('task9_')]
            return {'cases':[{k:c[k] for k in ('id','number','title','image_count','search_text')} for c in rows],'total':len(rows)}
        if not re.fullmatch(r'task9_(?:[1-9]|[12]\d|30)',key):raise ValueError('无效 Task9 病例')
        c=self.lab.case(key)
        return {**c,'number':int(key.split('_')[1]),'title':key+' · 查血钾与条件医嘱',
                'image_count':0,'images':[],'search_text':c['instruction'],
                'clinical_history':c['instruction']+'\n\n'+c['context']}
    @staticmethod
    def virtual_id(batch,metric,depth,case):return '~'.join(('batch',batch,metric,str(depth),case))
    def resolve(self,key):
        if key.startswith('batch~'):
            parts=key.split('~')
            if len(parts)!=5:raise ValueError('无效批量轨迹ID')
            _,batch,metric,depth,case=parts
            root=self.lab.batch_path(batch)
            if metric not in METRICS or depth not in ('1','2','3') or not re.fullmatch(r'task9_(?:[1-9]|[12]\d|30)',case):raise ValueError('无效批量轨迹')
            folder=root/'jobs'/metric/f'depth-{depth}'/case/'repeat-01'
            if not (folder/'trace.jsonl').exists():raise ValueError('该轨迹尚未启动')
            return folder,(root,metric,int(depth),case)
        return self.lab.path(key),None
    def raw_events(self,key):
        folder,virtual=self.resolve(key)
        if not virtual and key in self.lab.runs:
            run=self.lab.runs[key]
            with run.lock:return copy.deepcopy(run.events)
        events=[]
        for line in (folder/'trace.jsonl').open():
            try:events.append(json.loads(line))
            except ValueError:continue # An in-progress append may not be complete yet.
        return events
    def report(self,key,events=None):
        folder,virtual=self.resolve(key);events=self.raw_events(key) if events is None else events
        es=[({**e.get('data',{}),'kind':e['type'],'time':e['time']} if 'type' in e else e) for e in events]
        end=next((e for e in reversed(es) if e['kind']=='search_finished'),{})
        if virtual:
            root,metric,depth,case=virtual;plan=json.loads((root/'plan.json').read_text())
            summary=json.loads((root/'summary.json').read_text())
            done=json.loads((folder/'summary.json').read_text()) if (folder/'summary.json').exists() else {}
            active=any(j['case_id']==case and j['metric']==metric and j['depth']==depth for j in summary.get('active',[]))
            status='completed' if done else 'running' if active else 'interrupted'
            cfg={k:plan[k] for k in ('candidates','rollouts','eval_samples','max_steps')}
            return dict(id=key,case_id=case,case_number=int(case.split('_')[1]),metric=metric,depth=depth,config=cfg,
                status=status,read_only=True,created_at=es[0]['time'] if es else plan['created_at'],
                finished_at=es[-1]['time'] if done and es else None,steps=done.get('steps',end.get('steps',0)),
                model_requests=sum(e['kind']=='model_request' for e in es),prediction=end.get('prediction'),
                stop=done.get('stop'),official_success=done.get('official_success'),run_dir=str(folder),
                reference={'correct_answer_text':'按原 MedAgentBench Task9 规则，检查血钾、条件医嘱与 FINISH。评分器不向 Agent 提供标准答案。'},
                batch_progress=f"批量实验 {summary.get('completed',0)}/{summary.get('expected',270)} · 当前轨迹只读；可以另建手工搜索。")
        r=self.lab.get(key);cfg=r['config'];row=(r.get('results') or [{}])[-1]
        return dict(id=key,case_id=r['case_id'],case_number=int(r['case_id'].split('_')[1]),metric=cfg['metric'],depth=cfg['depth'],
            config={**cfg,'max_steps':cfg['max_rounds'],'rollouts':cfg.get('rollouts',1)},status=r['status'],read_only=False,
            created_at=r['created_at'],finished_at=r.get('finished_at'),steps=r['round'],
            model_requests=sum(e['kind']=='model_request' for e in es),prediction=end.get('prediction'),stop=end.get('stop'),
            official_success=(row.get('grade') or {}).get('success'),run_dir=str(folder),error=r['stage'] if r['status']=='failed' else None,
            reference={'correct_answer_text':'原 MedAgentBench Task9 官方评分：最终返回值与完整医嘱历史。'})
    def listing(self):
        # The picker needs metadata only. Do not load every trajectory's large
        # reasoning/FHIR trace just to populate a list as the batch grows.
        rows=[]
        for r in self.lab.list_runs()['runs']:
            cfg=r['config'];rows.append({'id':r['id'],'case_id':r['case_id'],
                'case_number':int(r['case_id'].split('_')[1]),'metric':cfg['metric'],
                'depth':cfg['depth'],'created_at':r['created_at'],'status':r['status'],'read_only':False})
        for b in self.lab.batches():
            root=self.lab.batch_path(b['id']);plan=json.loads((root/'plan.json').read_text())
            active={(j['metric'],j['depth'],j['case_id']) for j in b['summary'].get('active',[])}
            for job in plan.get('jobs',[]):
                metric,depth,case=job['metric'],job['depth'],job['case_id']
                folder=root/'jobs'/metric/f'depth-{depth}'/case/'repeat-01'
                trace=folder/'trace.jsonl'
                if not trace.exists():continue
                try:
                    with trace.open() as f:created=json.loads(f.readline())['time']
                except (ValueError,KeyError):created=plan.get('created_at')
                done=(folder/'summary.json').exists()
                rows.append({'id':self.virtual_id(b['id'],metric,depth,case),'case_id':case,
                    'case_number':int(case.split('_')[1]),'metric':metric,'depth':depth,'created_at':created,
                    'status':'completed' if done else 'running' if (metric,depth,case) in active else 'interrupted',
                    'read_only':True})
        rows.sort(key=lambda r:r['created_at'] or '',reverse=True)
        active=next((r['id'] for r in rows if not r['read_only'] and r['status'] in ('running','ready','cancelling')),None)
        return {'runs':rows,'active':active,'latest_batch':next((r['id'] for r in rows if r['read_only'] and r['status']=='running'),None)}
    def snapshot(self,key,after=0,limit=200):
        events=self.raw_events(key);after=max(0,int(after));limit=min(200,max(1,int(limit)))
        page=[event_view(e) for e in events if e['sequence']>after][:limit]
        last=page[-1]['sequence'] if page else after
        return {'report':self.report(key,events),'events':page,'last_sequence':last,
                'total_events':len(events),'has_more':bool(events and last<events[-1]['sequence'])}
    def detail(self,key,sequence):
        folder,_=self.resolve(key)
        for raw in self.raw_events(key):
            if raw['sequence']==sequence:
                e=event_view(raw,True)
                if e['kind']=='model_request' and e.get('request_path'):
                    path=(folder/e['request_path']).resolve()
                    if folder.resolve() not in path.parents:raise ValueError('无效请求路径')
                    with gzip.open(path,'rt') as f:e['request']=json.load(f)
                return e
        raise ValueError('事件不存在')
    def input(self,key):
        folder,virtual=self.resolve(key)
        for raw in self.raw_events(key):
            e=event_view(raw,True)
            if e['kind']=='model_request' and e.get('role')=='agent':
                req=self.detail(key,e['sequence'])['request'];p=req['payload']
                return {'history':p['messages'],'tools':self.lab.tools,
                        'generation_config':{k:v for k,v in p.items() if k not in ('messages','tools')}}
        # Before the first actor call, show the exact initial task history only.
        history=json.loads((folder/'input.json').read_text()).get('messages') if virtual and (folder/'input.json').exists() else None
        if not virtual:
            r=self.lab.runs.get(key)
            history=r.initial if r else json.loads((folder/'report.json').read_text()).get('initial_input')
        return {'history':history,'tools':self.lab.tools,'generation_config':{}} if history else None
    def start(self,payload):
        payload=dict(payload,max_rounds=payload.get('max_steps',8))
        row=self.lab.start(payload)
        return self.report(row['id'])
    def stop(self,key):
        _,virtual=self.resolve(key)
        if virtual:raise ValueError('批量实验只读，不能在手工搜索页停止或改写')
        self.lab.control(key,{'action':'stop'})
        return self.report(key)
    def export(self,key):
        folder,virtual=self.resolve(key)
        if not virtual:return self.lab.export(key)
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as z:
            for file in folder.rglob('*'):
                if file.is_file() and file.suffix!='.tmp':z.write(file,file.relative_to(folder))
        return stream.getvalue()
