#!/usr/bin/env python3
"""Frozen full-test cross-model replication; no answer reuse or Agent loop."""
from __future__ import annotations
import argparse,copy,gzip,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
SCRIPTS=HERE/'snapshot/scripts' if (HERE/'snapshot/scripts').is_dir() else HERE
sys.path.insert(0,str(SCRIPTS))
import medthink_vlm_confidence_full as F
B,V=F.B,F.V
ORIGINAL_PUBLISH=F.publish
ORIGINAL_EXTRACT=B.extract_final_answer

def publish(root,results,status):
 summary=ORIGINAL_PUBLISH(root,results,status)
 summary.update(reused_cases=0,new_cases_completed=len(results),generation_model='Qwen3.8-27B',judge_model='Qwen3.8-27B',
  correctness='Reference-guided Qwen3.8-27B diagnosis judge; the Qwen3.5 baseline used Qwen3.5-9B, so cross-model accuracy differences also include evaluator changes.')
 B.save(root/'summary.json',summary)
 progress=B.read(root/'progress.json');progress.update(reused_cases=0,new_cases_completed=len(results));B.save(root/'progress.json',progress)
 p=root/'report.html';p.write_text(p.read_text().replace('Qwen3.5','Qwen3.8-27B'))
 return summary

def sample(index,context,provider,folder):
 from ama.diagnosis_extraction import recover_diagnosis,VERSION
 from repair_vlm_confidence import token_scores
 path=folder/f'answer-{index:02d}.json'
 if path.exists():return B.read(path)
 response=provider.complete(context,label=f'vlm_answer/{index}',role='direct_vlm_sample',extra={'logprobs':True,'top_logprobs':5})
 if response['message'].get('tool_calls'):raise ValueError('Unexpected tool call in direct VQA')
 text=B.valid_content(response);answer=ORIGINAL_EXTRACT(text);recovered=None
 if not answer:
  recovered=recover_diagnosis(text);answer=recovered.answer if recovered else None
 if not answer:raise ValueError('No explicit unambiguous final diagnosis; generated response preserved')
 tokens=token_scores({'choices':[response['choice']]},text,recovered) if recovered else V.C.diagnosis_token_scores(response['choice'],answer)
 value={'index':index,'answer':answer,'content':text,'token_scores':tokens,'usage':response['usage'],'finish_reason':response['finish_reason'],'parser_version':VERSION}
 if recovered:value['diagnosis_recovery']=recovered.__dict__
 B.save(path,value);return value

def judge(index,answer,row,provider):
 context={'imaging_findings':row['case'].get('imaging_findings',''),'discussion':row['reference'].get('discussion','')}
 data={'QUESTION':B.R.QUESTION,'CLINICAL_HISTORY':row['case']['clinical_history'],'REFERENCE_DIAGNOSIS':row['reference']['correct_answer_text'],'REFERENCE_CONTEXT':context,'CANDIDATE_DIAGNOSIS':answer}
 attempts=[]
 for attempt,budget in enumerate([32768,65536],1):
  try:
   payload={k:v for k,v in B.J.GENERATION.items() if k not in ['model','messages']};payload['max_tokens']=budget
   response=provider.complete([{'role':'system','content':B.J.SYSTEM},{'role':'user','content':json.dumps(data,ensure_ascii=False)}],label=f'gold_judge/{index}/attempt-{attempt}',role='reference_judge',extra=payload)
   message=copy.deepcopy(response['message']);text=B.valid_content(response).strip()
   if text.startswith('```') and text.endswith('```'):text='\n'.join(text.splitlines()[1:-1])
   message['content']=text;value=B.J.parse_judgment(message,'\n'.join(context.values()))
   if value['requires_review']:value['score']=None
   return {**value,'evaluation_attempts':attempts,'output_budget':budget}
  except (OSError,B.ModelError):raise
  except Exception as exc:attempts.append({'attempt':attempt,'max_tokens':budget,'error':f'{type(exc).__name__}: {exc}'})
 raise ValueError('Judge remains unavailable after bounded scoring-only retries: '+json.dumps(attempts))

def prepare(root,source,repo):
 if root.exists():raise ValueError('A fresh isolated experiment directory is required')
 source=source.resolve();repo=repo.resolve();baseline=source/'repairs/parser_v4_rejudge_20261028T020827Z'
 root.mkdir(parents=True)
 shutil.copytree(source/'snapshot',root/'snapshot',ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['medthink_vlm_confidence_full.py','rescore_vlm_confidence.py','vlm_confidence_median.py','vlm_confidence_tables.py','repair_vlm_confidence.py']:
  shutil.copy2(repo/'scripts'/name,root/'snapshot/scripts'/name)
 for name in ['web_replicas.py','web_gpu.py','diagnosis_extraction.py']:
  shutil.copy2(repo/'src/ama'/name,root/'snapshot/src/ama'/name)
 # Lossless compression only: request payloads, labels and numeric measurements stay unchanged.
 p=root/'snapshot/scripts/medthink_confidence_benchmark.py';s=p.read_text()
 s=s.replace("def read(p):return json.loads(Path(p).read_text())", "def read(p):\n    p=Path(p)\n    return json.loads(gzip.decompress(p.read_bytes()).decode() if p.suffix=='.gz' else p.read_text())")
 s=s.replace('def save(p,v):R.save(p,v)', "def save(p,v):\n    p=Path(p)\n    if p.suffix!='.gz':return R.save(p,v)\n    p.parent.mkdir(parents=True,exist_ok=True)\n    raw=(json.dumps(v,ensure_ascii=False,indent=2)+'\\n').encode()\n    temp=p.with_name(p.name+'.tmp');temp.write_bytes(gzip.compress(raw,mtime=0));temp.replace(p)")
 s=s.replace("'response.json'","'response.json.gz'")
 p.write_text(s)
 p=root/'snapshot/scripts/medthink_vlm_confidence_full.py';p.write_text(p.read_text().replace("'*/response.json'","'*/response.json.gz'").replace("'attempt-*/response.json'","'attempt-*/response.json.gz'"))
 shutil.copytree(source/'inputs',root/'inputs',symlinks=False)
 rows=B.read(root/'inputs/cases.json');assert len(rows)==720 and len({r['id']for r in rows})==720
 config=B.read(repo/'ama.json');plan=copy.deepcopy(B.read(source/'plan.json'))
 generation=copy.deepcopy(plan['generation_config']);generation['model']='Qwen3.8-27B'
 plan.update(created_at=B.now(),runtime_repo=str(repo),model='qwen38-pool',generation_config=generation,web_pool=config['web_pool'],request_concurrency=64,case_concurrency=16,
  source_experiment=str(source),baseline_corrected=str(baseline),reused_cases=0,new_case_count=720,minimum_free_disk_gib=16,judge_model='Qwen3.8-27B',judge_max_tokens=[32768,65536])
 B.save(root/'plan.json',plan)
 protocol=copy.deepcopy(B.read(source/'protocol.json'));protocol.update(created_at=plan['created_at'],model=plan['model'],generation_config=generation,web_pool=plan['web_pool'],request_concurrency=64,case_concurrency=16,
  scope='All720 cases regenerated; zero previous answers reused.',judge_model='Qwen3.8-27B',baseline_judge_model='Qwen3.5-9B',judge_change_approved_by_user=True,
  judge_comparison_caveat='Both generation and reference evaluator change; accuracy is descriptive, not an isolated generator causal effect.',
  parser='Frozen v4 explicit final-content fallback; never extract from reasoning.',judge_max_tokens=[32768,65536],storage='Lossless gzip raw JSON responses; all original fields and response paths retained; completed answers never resampled.',baseline_corrected=str(baseline))
 B.save(root/'protocol.json',protocol);shutil.copy2(__file__,root/'runner.py')
 checks={str(p):B.sha(p) for parent in [source,baseline] for p in [parent/'results.json',parent/'summary.json',parent/'protocol.json']}
 checks.update({str(p):B.sha(p) for parent in [source,baseline] for p in parent.glob('cases/*/result.json')})
 B.save(root/'baseline_checksums.json',checks)
 frozen={str(p.relative_to(root)):B.sha(p) for parent in [root/'inputs',root/'snapshot'] for p in parent.rglob('*') if p.is_file()}
 frozen.update({name:B.sha(root/name) for name in ['plan.json','protocol.json','runner.py']})
 B.save(root/'manifest.json',{'created_at':B.now(),'frozen_files':frozen,'zero_reused_answers':True,'baseline_checksums_file':'baseline_checksums.json'})
 publish(root,[],'prepared')
 print(json.dumps({'root':str(root),'cases':720,'new_vqa_answers':5760,'reused_answers':0,'images':sum(len(r['images'])for r in rows)}))

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--prepare',action='store_true');p.add_argument('--execute',action='store_true');p.add_argument('--supervise',action='store_true');a=p.parse_args();root=a.root.resolve()
 F.publish=publish;V.sample=sample;B.judge=judge
 if a.prepare:prepare(root,a.source,HERE.parent)
 elif a.execute:F.execute(root)
 elif a.supervise:
  with (root/'runner.log').open('ab',buffering=0)as log:
   child=subprocess.Popen([sys.executable,str(root/'runner.py'),'--root',str(root),'--execute'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   B.save(root/'launch_worker.json',{'pid':child.pid,'time':B.now()});code=child.wait()
  B.save(root/'exit.json',{'code':code,'time':B.now()})
  sys.path.insert(0,str(HERE/'snapshot/src'))
  from ama.web_gpu import handoff
  from concurrent.futures import ThreadPoolExecutor
  hosts=list(dict.fromkeys(r['host']for r in B.read(root/'plan.json')['web_pool']['replicas']))
  with ThreadPoolExecutor(max_workers=len(hosts))as ex:restored=list(ex.map(lambda h:handoff(Path(B.read(root/'plan.json')['runtime_repo']),'restore',host=h),hosts))
  B.save(root/'gpu_restoration.json',dict(zip(hosts,restored)))
 else:p.error('Choose prepare, execute or supervise')
if __name__=='__main__':main()
