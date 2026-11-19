#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repair saved diagnoses and missing evaluations; never generate VQA answers."""
from __future__ import annotations
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(path)


def token_scores(raw, content, recovered):
    """Align an explicit recovered source span to existing logprobs, not new text."""
    rows=(raw['choices'][0].get('logprobs')or{}).get('content')or[]
    text=''.join(r.get('token','')for r in rows)
    body=text.rfind(content)
    if recovered.start < 0 or body < 0:
        return {'available':False,'reason':'recovered_span_not_aligned_to_existing_tokens'}
    start,end=body+recovered.start,body+recovered.end
    selected=[];pos=0
    for row in rows:
        stop=pos+len(row.get('token',''))
        if stop>start and pos<end and any(c.isalnum()for c in row.get('token','')):selected.append(row)
        pos=stop
    if not selected:return {'available':False,'reason':'no_diagnosis_tokens'}
    logs=[r.get('logprob')for r in selected]
    if not all(type(p)in(int,float)and math.isfinite(p)for p in logs):return {'available':False,'reason':'invalid_logprobs'}
    ent=[]
    for r in selected:
        ps=[math.exp(min(0,x['logprob']))for x in r.get('top_logprobs',[])]
        if not ps or sum(ps)>1.0001:continue
        rest=max(0,1-sum(ps));ent.append(-sum(p*math.log(p)for p in ps if p)-(rest*math.log(rest)if rest else 0))
    return {'available':True,'answer_token_count':len(selected),'token_geomean':math.exp(sum(logs)/len(logs)),
            'token_min':math.exp(min(logs)),'token_entropy_lower_bound_confidence':math.exp(-sum(ent)/len(ent))if ent else None,
            'source_span':[start,end],'alignment':'existing output tokens overlapping explicit diagnostic span; pure markup tokens excluded'}


def run(source, out, repo):
    sys.path.insert(0,str(repo/'src'))
    from ama.diagnosis_extraction import recover_diagnosis, VERSION
    from ama.web_replicas import WebReplicas, actual_batch_hosts
    from ama.web_gpu import handoff
    sys.path[:0]=[str(source/'snapshot/scripts'),str(source/'snapshot/search-depth')]
    import medthink_vlm_confidence as V
    import rescore_vlm_confidence as S
    B,C,J=V.B,V.C,V.B.J
    spec=importlib.util.spec_from_file_location('frozen_publish',source/'runner.py');F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)
    source_results=read(source/'results.json');inputs={r['id']:r for r in read(source/'inputs/cases.json')}
    catalog={(r['case_id'],r['sample']):r for r in read(source/'repairs/raw_missing_diagnosis_catalog_20261028.json')}
    if not (out/'plan.json').exists():
        out.mkdir(parents=True,exist_ok=True)
        config=read(repo/'ama.json');plan=read(source/'plan.json')
        plan.update(source_experiment=str(source),runtime_repo=str(repo),web_pool=config['web_pool'],
                    repair_policy='Never regenerate VQA. Keep valid original answers/judgments. Recover explicit final-content diagnoses, measure missing scores for those diagnoses, rejudge missing judgments only.',
                    parser_version=VERSION,judge_max_tokens=[32768,65536],case_concurrency=8)
        save(out/'plan.json',plan)
        proto=read(source/'protocol.json');proto.update(revision=plan,source_experiment=str(source),
            repair='Original VQA outputs unchanged; new scoring/measurement only. Judge criteria unchanged; failed evaluations receive a larger output budget.')
        save(out/'protocol.json',proto)
        shutil.copytree(source/'snapshot',out/'snapshot',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(repo/'src/ama/diagnosis_extraction.py',out/'snapshot/src/ama/diagnosis_extraction.py')
        for name in ['web_gpu.py','web_replicas.py']:shutil.copy2(repo/'src/ama'/name,out/'snapshot/src/ama'/name)
        (out/'inputs').symlink_to(source/'inputs',target_is_directory=True)
        checks={str(source/'results.json'):sha(source/'results.json'),str(source/'summary.json'):sha(source/'summary.json'),
                str(source/'protocol.json'):sha(source/'protocol.json')}
        checks.update({str(p):sha(p)for p in source.glob('cases/*/result.json')})
        save(out/'original_checksums.json',checks)
        save(out/'parser_audit.json',[{**e,'recovered':(r.__dict__ if r else None)}for e in catalog.values()for r in [recover_diagnosis(e['content'])]])
    plan=read(out/'plan.json');pool=WebReplicas(repo,plan['web_pool'])
    allowed={'reference_judge','gold_free_semantic_clustering','confidence_elicitation','binary_probability_probe'}
    class ScoringProvider(B.Provider):
        def complete(self,*args,role='agent',**kwargs):
            if role not in allowed:raise AssertionError('VQA/Agent generation is forbidden in this repair: '+role)
            return super().complete(*args,role=role,**kwargs)

    def judge(provider, answer, row, key):
        context={'imaging_findings':row['case'].get('imaging_findings',''),'discussion':row['reference'].get('discussion','')}
        data={'QUESTION':B.R.QUESTION,'CLINICAL_HISTORY':row['case']['clinical_history'],
              'REFERENCE_DIAGNOSIS':row['reference']['correct_answer_text'],'REFERENCE_CONTEXT':context,'CANDIDATE_DIAGNOSIS':answer}
        attempts=[]
        for attempt,budget in enumerate([32768,65536],1):
            try:
                payload={k:v for k,v in J.GENERATION.items()if k not in ['model','messages']};payload['max_tokens']=budget
                response=provider.complete([{'role':'system','content':J.SYSTEM},{'role':'user','content':json.dumps(data,ensure_ascii=False)}],
                    label=f'repair_judge/{key}/attempt-{attempt}',role='reference_judge',extra=payload)
                message=copy.deepcopy(response['message']);text=B.valid_content(response).strip()
                if text.startswith('```')and text.endswith('```'):text='\n'.join(text.splitlines()[1:-1])
                message['content']=text
                value=J.parse_judgment(message,'\n'.join(context.values()))
                if value['requires_review']:value['score']=None
                return {'status':'completed','value':value,'repair_attempts':attempts,'output_budget':budget}
            except Exception as exc:
                attempts.append({'attempt':attempt,'max_tokens':budget,'error':f'{type(exc).__name__}: {exc}'})
        return {'status':'measurement_failed','error':attempts[-1]['error'],'repair_attempts':attempts}

    def case_job(original):
        cid=original['case_id'];folder=out/'cases'/cid
        if(folder/'result.json').exists():return read(folder/'result.json')
        folder.mkdir(parents=True,exist_ok=True)
        trace=B.R.Trace(folder)
        if(folder/'trace.jsonl').exists():
            events=[json.loads(line)for line in(folder/'trace.jsonl').open()]
            trace.sequence=max((e['sequence']for e in events),default=0)
            trace.request_sequence=max((e.get('call',0)for e in events),default=0)
        provider=ScoringProvider(plan['model'],plan['generation_config'],pool.endpoints,trace,pool=pool,timeout=1800,retries=2)
        result=copy.deepcopy(original);result['source_case_directory']=str(source/'cases'/cid)
        row=inputs[cid];recovered_samples=[];source_raw_checks={};new_tokens={}
        for a in result['rows']:
            if a.get('answer'):continue
            entry=catalog.get((cid,a['sample']))
            if not entry:continue
            recovered=recover_diagnosis(entry['content'])
            if not recovered:continue
            path=Path(entry['path']);blob=path.read_bytes();source_raw_checks[str(path)]=hashlib.sha256(blob).hexdigest();raw=json.loads(blob)
            a['original_sample_error']=a.pop('sample_error',None);a['answer']=recovered.answer
            a['diagnosis_recovery']={**recovered.__dict__,'parser_version':VERSION,'response_path':str(path),'response_sha256':source_raw_checks[str(path)],'finish_reason':entry['finish']}
            a['f1']=B.R.token_f1(a['answer'],row['reference']['correct_answer_text']);recovered_samples.append(a['sample'])
            new_tokens[a['sample']]=token_scores(raw,entry['content'],recovered)
        answers=[a.get('answer')for a in result['rows']]
        if recovered_samples or not original.get('distribution'):
            clusters=V.safe(lambda:B.classify_answers(answers,provider));save(folder/'semantic_clusters.json',clusters)
            distribution=C.distribution_scores(answers,clusters['value'])if clusters['status']=='completed'else None
            result['distribution']=distribution
        else:distribution=result['distribution']
        lexical=C.distribution_scores(answers,[[i]for i in range(8)]);result['lexical']=lexical
        if recovered_samples:
            embedding=V.safe(lambda:C.embedding_scores(answers,B.EmbeddingCache(event_prefix='repair').vectors([a or 'INVALID SAMPLE'for a in answers],trace,'updated_diagnoses_only_no_gold')))
            save(folder/'embedding_scores.json',embedding)
        else:embedding=None
        context=None
        if recovered_samples:context,_=V.build_context(source,row)
        def assess(a):
            i=a['sample']
            if not a.get('answer'):return a
            for key in ['lexical_support_loo','lexical_entropy_confidence','lexical_modal_mass']:a['scores'][key]=lexical[key][i]if isinstance(lexical[key],list)else lexical[key]
            for key in ['semantic_support_loo','semantic_entropy_confidence','semantic_modal_mass']:
                a['scores'][key]=(distribution[key][i]if isinstance(distribution[key],list)else distribution[key])if distribution else None
            if embedding is not None:a['scores']['embedding_support_loo']=embedding['value']['embedding_support_loo'][i]if embedding['status']=='completed'else None
            if i in recovered_samples:
                tokens=new_tokens[i];save(folder/f'recovered_token_scores-{i:02d}.json',tokens)
                a['scores'].update({k:tokens.get(k)for k in ['token_geomean','token_min','token_entropy_lower_bound_confidence']})
                def self_score():
                    response=provider.complete(context+[{'role':'user','content':B.SELF_PROMPT+json.dumps(a['answer'])}],
                        label=f'recovered_confidence/{i}/self',role='confidence_elicitation',extra={'response_format':{'type':'json_object'}})
                    return S.explicit_scores(response['choice'])
                ss=V.safe(self_score);pt=V.safe(lambda:B.p_true('recovered-'+str(i),a['answer'],context,provider))
                a['self_assessment']=ss;a['p_true']=pt
                if ss['status']=='completed':
                    a['scores']['verbal_probability']=ss['value']['probability_correct'];a['scores']['evidence_sufficiency_proxy']=ss['value']['evidence_sufficiency']/10
                if pt['status']=='completed':a['scores']['p_true_balanced']=pt['value']['probability']
            return a
        with ThreadPoolExecutor(max_workers=8)as executor:result['rows']=list(executor.map(assess,result['rows']))
        # Keep every existing valid judgment, and share replacements for identical diagnoses.
        existing={a['answer']:a['reference_judge']for a in original['rows']if a.get('answer')and type(a.get('correct'))is int}
        needed=list(dict.fromkeys(a['answer']for a in result['rows']if a.get('answer')and a['correct']is None and a['answer']not in existing))
        with ThreadPoolExecutor(max_workers=8)as executor:
            futures={executor.submit(judge,provider,answer,row,hashlib.sha256(answer.encode()).hexdigest()[:16]):answer for answer in needed}
            replacements={futures[f]:f.result()for f in as_completed(futures)}
        for a in result['rows']:
            if not a.get('answer')or a['correct']is not None:continue
            verdict=existing.get(a['answer'])or replacements[a['answer']]
            a['original_reference_judge']=a.get('reference_judge');a['reference_judge']=verdict
            a['correct']=verdict['value']['score']if verdict['status']=='completed'else None
        result.update(repair={'recovered_samples':recovered_samples,'new_unique_judgments':len(needed),'raw_source_checksums':source_raw_checks},finished_at=B.now())
        save(folder/'source_response_checksums.json',source_raw_checks);save(folder/'result.json',result)
        return result

    results=[];failures=[]
    try:
        save(out/'gpu_preparation.json',pool.begin('confidence-repair'))
        (out/'cases').mkdir(exist_ok=True)
        jobs=[]
        for case in source_results:
            changed=any(not a.get('answer')or a.get('correct')is None for a in case['rows'])or not case.get('distribution')
            if changed:jobs.append(case)
            else:
                results.append(copy.deepcopy(case))
                target=out/'cases'/case['case_id']
                if not target.exists():target.symlink_to(source/'cases'/case['case_id'],target_is_directory=True)
        save(out/'progress.json',{'status':'repairing','completed_cases':len(results),'expected_cases':720,'jobs':len(jobs)})
        with ThreadPoolExecutor(max_workers=plan.get('case_concurrency',32))as executor:
            futures={executor.submit(case_job,c):c['case_id']for c in jobs}
            for future in as_completed(futures):
                try:results.append(future.result())
                except Exception as exc:failures.append({'case_id':futures[future],'error':repr(exc)});save(out/'worker_errors.json',failures)
                save(out/'progress.json',{'status':'repairing','completed_cases':len(results),'expected_cases':720,
                    'labeled_answers':sum(type(a.get('correct'))is int for c in results for a in c['rows']),'failed_cases':len(failures)})
        if failures:raise RuntimeError('Some repairs failed; saved completed cases can be resumed')
    finally:
        pool.stop_health_monitor();save(out/'pool_final.json',pool.snapshot())
        # All scoring futures have finished. Exclude this worker when checking other batches.
        commands=subprocess.check_output(['ps','-axo','pid=,command='],text=True).splitlines()
        other=[s.split(None,1)[1]for s in commands if len(s.split(None,1))==2 and int(s.split(None,1)[0])!=os.getpid()]
        hosts=set(r['host']for r in plan['web_pool']['replicas']);blocked=actual_batch_hosts(other,hosts)
        spec=importlib.util.spec_from_file_location('completion_check',repo/'scripts/restore_gpus_after_experiment.py');M=importlib.util.module_from_spec(spec);spec.loader.exec_module(M)
        states=[M.ui_state(port)for port in [7860,7861]]
        if not blocked and all(s['status']in['idle','no_listener']for s in states):
            with ThreadPoolExecutor(max_workers=len(hosts))as executor:values=list(executor.map(lambda host:handoff(repo,'restore',host=host),sorted(hosts)))
            save(out/'gpu_restoration.json',dict(zip(sorted(hosts),values)))
        else:save(out/'gpu_restoration.json',{'status':'skipped_actual_or_uncertain_task','other_batches':sorted(blocked),'ui':states})
    checks=read(out/'original_checksums.json');assert all(sha(Path(p))==h for p,h in checks.items())
    F.publish(out,sorted(results,key=lambda r:r['case_id']),'completed')
    save(out/'exit.json',{'code':0,'time':B.now()})
    save(out/'validation.json',{'original_files_unchanged':True,'original_valid_diagnoses_unchanged':all(
        b.get('answer')==a.get('answer')for old,new in zip(source_results,sorted(results,key=lambda r:r['case_id']))
        for a,b in zip(old['rows'],new['rows'])if a.get('answer')),
        'original_valid_labels_unchanged':all(b.get('correct')==a.get('correct')for old,new in zip(source_results,sorted(results,key=lambda r:r['case_id']))for a,b in zip(old['rows'],new['rows'])if type(a.get('correct'))is int),
        'vqa_generation_calls':0,'allowed_model_roles':sorted(allowed),'recovered_diagnoses':sum(bool(a.get('diagnosis_recovery'))for c in results for a in c['rows'])})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--repo',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:parser.error('Use --execute for new scoring only; VQA generation is always forbidden')
    try:run(args.source.resolve(),args.out.resolve(),args.repo.resolve())
    except Exception as exc:save(args.out/'error.json',{'error':repr(exc),'time':time.time()});raise
