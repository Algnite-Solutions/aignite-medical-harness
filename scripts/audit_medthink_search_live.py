"""Read-only snapshot audit of live MedThink search selection and Web parity."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from statistics import mean,median
from zoneinfo import ZoneInfo
import copy,gzip,hashlib,json,math,re,sys,urllib.request

REPO=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(REPO/'src'),str(REPO/'search-depth')]
from block_search_v2 import final_diagnosis
from metrics_v2 import PROBE_PROMPTS

def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def parse_time(s):return datetime.fromisoformat(s)
def quantile(values,q):
    return sorted(values)[round((len(values)-1)*q)] if values else None

def main():
    root=Path((REPO/'runs/experiments/medthink_search_current_latest.txt').read_text().strip())
    cutoff=datetime.now(timezone.utc)
    out=root/'audits'/('live_'+cutoff.strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True)
    plan=json.loads((root/'plan.json').read_text())
    manifest=json.loads((root/'manifest.json').read_text())
    frozen_ok=all(sha((root/p).read_bytes())==s for p,s in manifest['files_sha256'].items())
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open('http://127.0.0.1:7860/api/search/config',timeout=5) as r:web=json.load(r)
    config_checks={key:all(s[key]==web['defaults'][key] for s in plan['settings'].values()) for key in [
        'candidates','rollouts','eval_samples','max_steps','semantic_similarity_floor','branch_workers','eval_workers']
        if key in web['defaults']}
    config_checks.update({
        'system':plan['system_prompt']==web['defaults']['system'],
        'question':plan['question']==web['defaults']['question'],
        'tools':plan['tools']==web['defaults']['tools'],
        'max_inflight':plan['max_inflight']==web['defaults']['max_inflight'],
        'max_api_calls':plan['max_api_calls']==web['defaults']['max_api_calls'],
        'answer_parser':plan['answer_parser_version']==web['answer_parser_version'],
        'endpoints':set(plan['base_urls'])==set(web['models'][0]['base_urls']),
        'image_delivery':plan['image_delivery']==web['image_delivery']})
    source_parity={str(p.relative_to(root/'snapshot')):sha(p.read_bytes())==sha((REPO/p.relative_to(root/'snapshot')).read_bytes())
        for p in (root/'snapshot').rglob('*.py') if str(p.relative_to(root/'snapshot')).startswith(('src/ama/','search-depth/'))}
    totals=Counter();tool_totals=Counter();tool_errors=Counter();invalid=Counter();endpoints=Counter()
    durations=defaultdict(list);response_times=[];jobs=[];violations=[];selections=[];parser_examples=[];requests_checked=0
    probes_checked=0;terminal_probes=0;latest=[];completed=[];snapshots={};all_sample_scores=[]
    for trace in sorted(root.glob('jobs/**/trace.jsonl')):
        raw=trace.read_bytes();events=[]
        for line in raw.splitlines():
            try:e=json.loads(line)
            except ValueError:continue
            if parse_time(e['time'])<=cutoff:events.append(e)
        raw_snapshot=b'\n'.join(json.dumps(e,ensure_ascii=False).encode() for e in events)+b'\n'
        relative=trace.relative_to(root)
        snapshot_path=out/'snapshots'/(str(relative).replace('/','__')+'.gz')
        snapshot_path.parent.mkdir(exist_ok=True)
        with gzip.open(snapshot_path,'wb') as f:f.write(raw_snapshot)
        snapshots[str(relative)]={'sha256':sha(raw_snapshot),'events':len(events),'captured_bytes_sha256':sha(raw)}
        initial=json.loads((trace.parent/'initial_input.json').read_text())
        responses={e['label']:e for e in events if e['kind']=='model_response' and e.get('role')=='agent'}
        tool_results={(e['label'],e['tool_call_id']):e for e in events if e['kind']=='tool_result'}
        steps={e['label']:e for e in events if e['kind']=='branch_step'}
        model_responses={e['label']:e for e in events if e['kind']=='model_response'}
        current=copy.deepcopy(initial['history']);committed_steps=0;last_score=None;contexts={'initial':(current,False,None)}
        checkpoint_count=0;job_counts=Counter();job_requests=0;job_responses=0;job_tools=Counter();job_errors=Counter()
        def branch(label):
            root_label=label.split('/path-')[0]
            labels=[root_label+'/step-001']+sorted(k for k in steps if k.startswith(label+'/step-'))
            hist=copy.deepcopy(current);terminal=False;answer=None;before_terminal=None
            used=0
            for label_step in labels:
                if label_step not in steps:continue
                used+=1;message=copy.deepcopy(responses[label_step]['message']);message.setdefault('role','assistant')
                if not message.get('tool_calls'):
                    before_terminal=copy.deepcopy(hist);terminal=True;answer=final_diagnosis(message.get('content'))
                hist.append(message)
                for call in message.get('tool_calls') or []:
                    returned=tool_results[(label_step,call['id'])]
                    hist.append({'role':'tool','tool_call_id':call['id'],'content':returned['content']})
            return hist,terminal,answer,before_terminal,used
        # Contexts are indexed while replaying the committed path, not from future states.
        for e in events:
            kind=e['kind'];totals[kind]+=1;job_counts[kind]+=1
            if kind=='model_request':endpoints[e['endpoint']]+=1;job_requests+=1
            if kind=='model_response':
                job_responses+=1;response_times.append(parse_time(e['time']))
                durations[e.get('role')].append(e['duration_ms']/1000)
                if e.get('finish_reason') in ('length','max_tokens'):totals['truncated_responses']+=1
                if not e.get('message',{}).get('content') and not e.get('message',{}).get('tool_calls'):totals['reasoning_only_responses']+=1
            if kind=='model_error':job_errors[e['error']]+=1
            if kind=='tool_result':
                name=e['name'];tool_totals[name]+=1;job_tools[name]+=1
                try:body=json.JSONDecoder().raw_decode(e['content'])[0]
                except ValueError:body=None
                if e.get('status')=='error':
                    msg=body.get('error',e['content']) if isinstance(body,dict) else e['content']
                    tool_errors[name+': '+msg]+=1;job_errors[msg]+=1
                elif name=='pubmed_search':
                    totals['pubmed_empty' if body==[] else 'pubmed_nonempty']+=1
            if kind=='metric_sample' and e['sample'].get('error'):
                invalid[e['sample']['error']]+=1
                if len(parser_examples)<25:
                    response=model_responses.get(e['label']+f"/sample-{e['index']:03d}",{})
                    parser_examples.append({'job':str(relative),'label':e['label'],'error':e['sample']['error'],
                                            'content':response.get('message',{}).get('content')})
            if kind=='checkpoint_started':
                expected=min(initial['config']['depth'],initial['config']['max_steps']-committed_steps)
                if e['horizon']!=expected:violations.append({'job':str(relative),'kind':'horizon','checkpoint':e['checkpoint']})
            if kind=='metric_evaluation':
                if e['label']=='initial':context=current;terminal=False;answer=None
                else:
                    hist,terminal,answer,before,used=branch(e['label'].removesuffix('/evaluate'))
                    context=before if terminal else hist
                contexts[e['label']]=(context,terminal,answer)
                if e['metric']=='semantic_concentration' and terminal:
                    if e.get('semantic_score_mode')!='terminal_answer_support' or e.get('terminal_answer')!=answer:
                        violations.append({'job':str(relative),'kind':'terminal_anchor','label':e['label'],'mode':e.get('semantic_score_mode')})
                requested=1 if e['metric']=='oracle_similarity' and terminal else 8
                if e['requested_samples']!=requested or e['valid_samples']+e['invalid_samples']!=requested:
                    violations.append({'job':str(relative),'kind':'sample_count','label':e['label']})
                if e['metric']=='evidence_sufficiency':
                    calc=sum(s['evidence_sufficiency'] for s in e['samples'] if not s.get('error'))/requested
                    if not math.isclose(calc,e['score'],abs_tol=1e-9):violations.append({'kind':'evidence_mean','job':str(relative)})
                if e['metric']=='oracle_similarity' and e['usable']:
                    calc=(sum(s['oracle_similarity'] for s in e['samples'] if not s.get('error'))-e['invalid_samples'])/requested
                    if not math.isclose(calc,e['score'],abs_tol=1e-9):violations.append({'kind':'oracle_mean','job':str(relative)})
                if e['metric']=='semantic_concentration' and e['usable']:
                    calc=sum(s.get('semantic_support',0) for s in e['samples'] if not s.get('error'))/requested
                    if not math.isclose(calc,e['score'],abs_tol=1e-9):violations.append({'kind':'semantic_mean','job':str(relative)})
            if kind=='checkpoint_selected':
                checkpoint_count+=1
                viable=[r for r in e['candidate_endpoints'] if r['evaluation']['usable']]
                best=max(viable,key=lambda r:r['evaluation']['score'])
                hist,terminal,answer,before,used=branch(e['selected'])
                checks={'selected_argmax':best['label']==e['selected'],
                        'selected_score':best['evaluation']['score']==e['selected_score'],
                        'history_is_selected_branch_only':hist==e['history'],
                        'actual_action_count':used==e['committed_actions'],
                        'committed_count':committed_steps+used==e['committed_steps']}
                for key,passed in checks.items():
                    if not passed:violations.append({'job':str(relative),'kind':key,'checkpoint':e['checkpoint']})
                tied=sum(r['evaluation']['score']==best['evaluation']['score'] for r in viable)
                terminal_alternatives=sum(branch(r['label'])[1] for r in viable)
                selections.append({'job':str(relative),'checkpoint':e['checkpoint'],'selected':e['selected'],
                        'metric':initial['config']['metric'],'depth':initial['config']['depth'],'horizon':e['horizon'],
                        'selected_score':e['selected_score'],'signed_gain':e['signed_gain'],'viable':len(viable),'max_tie_count':tied,
                        'selected_terminal':terminal,'terminal_alternatives':terminal_alternatives,'checks':checks})
                current=hist;committed_steps=e['committed_steps'];last_score=e['selected_score']
        # Every actual probe request must equal the evidence context followed by its probe prompt.
        for e in events:
            if e['kind']!='model_request' or e.get('role')!='metric_probe':continue
            evaluation=e['label'].rsplit('/sample-',1)[0]
            if evaluation not in contexts:continue  # Still-in-flight evaluation, no emitted score yet.
            context,terminal,answer=contexts[evaluation]
            with gzip.open(trace.parent/e['request_path'],'rt') as f:request=json.load(f)['payload']
            expected=context+[{'role':'user','content':PROBE_PROMPTS[initial['config']['metric']]}]
            probes_checked+=1;terminal_probes+=terminal
            if request['messages']!=expected:violations.append({'job':str(relative),'kind':'probe_context','label':e['label']})
            if request.get('tools'):violations.append({'job':str(relative),'kind':'probe_has_tools'})
        for e in events:
            if e['kind']=='model_request' and e.get('role')=='agent':
                with gzip.open(trace.parent/e['request_path'],'rt') as f:p=json.load(f)['payload']
                requests_checked+=1
                if {t['function']['name'] for t in p['tools']}!={'pubmed_search','analyze_images'}:
                    violations.append({'job':str(relative),'kind':'agent_tools'})
                if any(isinstance(m.get('content'),list) for m in p['messages']):violations.append({'job':str(relative),'kind':'main_pixels'})
        finish=next((e for e in reversed(events) if e['kind']=='search_finished'),None)
        if finish:
            completed.append({'job':str(relative),'metric':initial['config']['metric'],'depth':initial['config']['depth'],
                    'stop':finish['stop'],'steps':finish['steps'],'prediction':finish['prediction'],
                    'requests':job_requests,'duration_seconds':(parse_time(finish['time'])-parse_time(events[0]['time'])).total_seconds()})
        jobs.append({'job':str(relative),'metric':initial['config']['metric'],'depth':initial['config']['depth'],
              'image_count':len(initial['images']),'committed_steps':committed_steps,'checkpoints_selected':checkpoint_count,
              'requests':job_requests,'responses':job_responses,'tools':dict(job_tools),'errors':dict(job_errors),
              'last_event_at':events[-1]['time'],'finished':bool(finish)})
    elapsed=(cutoff-parse_time(json.loads((root/'worker.json').read_text())['started_at'])).total_seconds()
    rates={str(minutes):sum(t>cutoff.replace() - __import__('datetime').timedelta(minutes=minutes) for t in response_times)/minutes for minutes in [5,10,15]}
    response_rate=rates['10']
    # Not a confidence interval: successful early completions are a censored, small sample.
    avg_cost=mean(r['requests'] for r in completed) if completed else None
    result={'captured_at_shanghai':cutoff.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),
         'root':str(root),'elapsed_minutes':elapsed/60,'completed':len(completed),'expected':450,'active_jobs':sum(not j['finished'] for j in jobs),
         'counters':dict(totals),'tools':dict(tool_totals),'tool_errors':dict(tool_errors),'invalid_probe_reasons':dict(invalid),
         'endpoint_requests':dict(endpoints),'model_latency_seconds':{k:{'count':len(v),'median':median(v),'p90':quantile(v,.9)} for k,v in durations.items()},
         'responses_per_minute':rates,'completed_job_mean_requests':avg_cost,
         'remaining_hours_if_completed_job_cost_is_representative':((450-len(completed))*avg_cost/response_rate/60) if avg_cost and response_rate else None,
         'remaining_hours_naive_completed_rate':((450-len(completed))/(len(completed)/elapsed)/3600) if completed else None,
         'eta_limitation':'Only early completed trajectories; censored active jobs can be longer. Neither estimate is a reliable deadline.',
         'web_default_config_checks':config_checks,'web_source_parity':source_parity,'frozen_manifest_valid':frozen_ok,
         'selection_checkpoints':len(selections),'probe_contexts_verified':probes_checked,'terminal_probe_contexts_verified':terminal_probes,
         'agent_requests_verified':requests_checked,'audit_violations':violations,'max_score_ties':sum(r['max_tie_count']>1 for r in selections),
         'negative_gains':sum(r['signed_gain'] is not None and r['signed_gain']<0 for r in selections),
         'nonterminal_selected_with_terminal_alternative':sum(not r['selected_terminal'] and r['terminal_alternatives']>0 for r in selections),
         'completed_jobs':completed,'jobs':jobs}
    save(out/'summary.json',result);save(out/'selections.json',selections);save(out/'parser_examples.json',parser_examples)
    save(out/'trace_snapshots.json',snapshots)
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    save(out/'checksums.json',{str(p.relative_to(out)):sha(p.read_bytes()) for p in out.rglob('*') if p.is_file()})
    (root/'audits/live_latest.txt').write_text(str(out)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['web_source_parity','jobs']},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
