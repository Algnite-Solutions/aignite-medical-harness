#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Machine-local completion watcher; file-only analysis, comparison, GPU restore."""
import argparse,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(root):
 repo=Path(read(root/'plan.json')['runtime_repo']);baseline=Path(read(root/'plan.json')['baseline_corrected']);analysis=root/'analysis';analysis.mkdir(exist_ok=True)
 while True:
  progress=read(root/'progress.json');exit_record=read(root/'exit.json')if(root/'exit.json').exists()else None
  if progress['status']=='completed' and progress['completed_cases']==720 and exit_record and exit_record['code']==0:break
  save(root/'postprocess_status.json',{'status':'waiting_for_full_generation','progress':progress,'last_exit':exit_record,'no_model_calls':True})
  time.sleep(30)
 save(root/'postprocess_status.json',{'status':'analyzing_full_results','no_model_calls':True})
 plan=read(baseline/'analysis/plan.json');save(analysis/'plan.json',plan)
 env=dict(os.environ,MPLCONFIGDIR=str(analysis/'mpl-cache'))
 with(root/'analysis.log').open('ab',buffering=0)as log:
  subprocess.run([plan['plot_python'],str(analysis/'finalize_full_vlm_confidence.py'),'--root',str(root),'--analysis',str(analysis)],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
  subprocess.run([plan['plot_python'],str(analysis/'compare_vlm_confidence_models.py'),'--root',str(root),'--baseline',str(baseline),'--out',str(analysis/'qwen35_comparison'),'--plots-module',str(analysis/'analyze_vlm_confidence_correlations.py')],stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
 p=analysis/'report.html';s=p.read_text().replace('原始50例复用，新增670例独立汇总。','本轮720例全部重新生成，前50例和51–720例仅用于与旧实验相同子集的补充分析。')
 s=s.replace('</ul>','<li><a href="qwen35_comparison/report.html">Qwen3.8 vs Qwen3.5：同病例子集的置信度—正确率相关性对比</a></li></ul>');p.write_text(s)
 # The comparison is the primary report; do not overwrite the original model's report.
 target=repo.parent/'MedThinkVQA_Qwen3.8_vs_Qwen3.5_置信度相关性对比_20261028.md'
 shutil.copy2(analysis/'qwen35_comparison/report.md',target)
 checks=read(root/'baseline_checksums.json');assert all(sha(Path(p))==h for p,h in checks.items())
 sys.path.insert(0,str(repo/'src'));from ama.web_gpu import handoff
 from concurrent.futures import ThreadPoolExecutor
 operational=read(root/'active_execution.json');pool=operational.get('web_pool',read(root/'plan.json')['web_pool'])
 hosts=list(dict.fromkeys(r['host']for r in pool['replicas']))
 with ThreadPoolExecutor(max_workers=len(hosts))as ex:restored=list(ex.map(lambda h:handoff(repo,'restore',host=h),hosts))
 save(root/'final_gpu_restoration.json',dict(zip(hosts,restored)))
 save(root/'postprocess_status.json',{'status':'completed','time':time.time(),'primary_report':str(target),'comparison_html':str(analysis/'qwen35_comparison/report.html'),'baseline_files_unchanged':True,'no_model_calls':True})
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
 try:run(a.root.resolve())
 except Exception as e:save(a.root/'postprocess_status.json',{'status':'failed','error':repr(e)});raise
