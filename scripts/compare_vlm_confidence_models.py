#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only cross-model confidence/correctness correlations and scientific plots."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,time
import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def corr(x,y):
 x=np.asarray(x);y=np.asarray(y);x=x-x.mean();y=y-y.mean();d=np.linalg.norm(x)*np.linalg.norm(y)
 return float(np.dot(x,y)/d) if d>1e-15 else None
def rows_corr(x,y):
 x=x-x.mean(axis=1,keepdims=True);y=y-y.mean(axis=1,keepdims=True)
 d=np.sqrt((x*x).sum(1)*(y*y).sum(1));return np.divide((x*y).sum(1),d,out=np.full(len(x),np.nan),where=d>1e-15)
def paired_interval(old,new,draws=10000):
 if len(old)<3:return None
 old=np.asarray(old);new=np.asarray(new);rng=np.random.default_rng(20261027)
 pearson=[];spearman=[]
 for start in range(0,draws,200):
  idx=rng.integers(0,len(old),(min(200,draws-start),len(old)))
  ox,oy=old[idx,0],old[idx,1];nx,ny=new[idx,0],new[idx,1]
  pearson.extend(rows_corr(nx,ny)-rows_corr(ox,oy))
  spearman.extend(rows_corr(rankdata(nx,axis=1),rankdata(ny,axis=1))-rows_corr(rankdata(ox,axis=1),rankdata(oy,axis=1)))
 out={}
 for key,values in [('pearson_delta',pearson),('spearman_delta',spearman)]:
  values=np.asarray(values);values=values[np.isfinite(values)]
  out[key]={'low':float(np.quantile(values,.025)),'high':float(np.quantile(values,.975)),'valid_draws':len(values)} if len(values) else None
 return out

def run(baseline,root,out,plots_module):
 spec=importlib.util.spec_from_file_location('frozen_correlation_methods',plots_module);C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)
 old_results=read(baseline/'results.json');new_results=read(root/'results.json');old_summary=read(baseline/'summary.json');new_summary=read(root/'summary.json')
 assert len(old_results)==len(new_results)==720
 checks={str(p):sha(p)for p in [baseline/'results.json',baseline/'summary.json',root/'results.json',root/'summary.json']}
 out.mkdir(parents=True,exist_ok=True);plots=out/'plots';plots.mkdir(exist_ok=True)
 methods=[r['method']for r in new_summary['methods']];table=[]
 for method in methods:
  record={'method':method,'name':C.ENGLISH[method],'matched_cases':{}}
  for name,options in [('available',{}),('within_answer_paired',{'paired':True}),('complete_eight',{'complete_only':True})]:
   old={r['case_id']:r for r in C.points_for(old_results,method,**options)};new={r['case_id']:r for r in C.points_for(new_results,method,**options)}
   ids=sorted(set(old)&set(new));op=[old[i]for i in ids];np_=[new[i]for i in ids]
   a,b=C.basic(op),C.basic(np_)
   result={'case_ids':ids,'n_cases':len(ids),'qwen35':a,'qwen38':b,
    'delta_pearson':None if a['pearson_r']is None or b['pearson_r']is None else b['pearson_r']-a['pearson_r'],
    'delta_spearman':None if a['spearman_rho']is None or b['spearman_rho']is None else b['spearman_rho']-a['spearman_rho']}
   if name=='available':
    result['paired_case_bootstrap_95']=paired_interval([(p['confidence'],p['accuracy'])for p in op],[(p['confidence'],p['accuracy'])for p in np_])
    save(out/'points'/f'{method}.json',{'qwen35':op,'qwen38':np_})
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),sharex=True,sharey=True)
    for ax,points,stats,title,color in [(axes[0],op,a,'Qwen3.5-9B','#2878b5'),(axes[1],np_,b,'Qwen3.8-27B','#e17c35')]:
     x=np.array([p['confidence']for p in points]);y=np.array([p['accuracy']for p in points]);complete=np.array([p['complete_eight']for p in points],dtype=bool)
     ax.scatter(x[complete],y[complete],s=18,alpha=.45,color=color,marker='o',label='8 scores + 8 labels')
     ax.scatter(x[~complete],y[~complete],s=27,alpha=.65,color=color,marker='^',label='Partially observed')
     if stats['slope']is not None:
      grid=np.linspace(float(x.min()),float(x.max()),100);ax.plot(grid,stats['intercept']+stats['slope']*grid,color=color,lw=2)
     r=stats['pearson_r'];rho=stats['spearman_rho'];ax.set_title(f'{title}\nn={len(points)}, r={r:.3f}, rho={rho:.3f}' if r is not None and rho is not None else f'{title}\nn={len(points)}; correlation unavailable')
     ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='Case mean confidence / metric score');ax.grid(alpha=.15);ax.legend(fontsize=7,loc='best')
    axes[0].set_ylabel('Case accuracy on valid reference labels');fig.suptitle(C.ENGLISH[method]);fig.tight_layout()
    for suffix in ['png','svg','pdf']:fig.savefig(plots/f'{method}.{suffix}',dpi=180,bbox_inches='tight')
    plt.close(fig)
   record['matched_cases'][name]=result
  table.append(record)
 save(out/'correlations_comparison.json',table)
 caveat='Both the VQA generator and the reference evaluator change from Qwen3.5-9B to Qwen3.8-27B. Differences are descriptive and cannot isolate a generator-only effect. No original answers or baseline labels were rewritten.'
 save(out/'summary.json',{'baseline':str(baseline),'new_experiment':str(root),'primary_analysis':'Case-level confidence versus correctness correlations on common case subsets.','caveat':caveat,
  'baseline_labels':old_summary['labeled_answers'],'new_labels':new_summary['labeled_answers'],'baseline_accuracy':old_summary['accuracy_on_labeled'],'new_accuracy':new_summary['accuracy_on_labeled'],'source_checksums':checks})
 f=lambda x:'—'if x is None else f'{x:.4f}'
 md=['# MedThinkVQA：Qwen3.8-27B与Qwen3.5-9B置信度—正确率对比\n',
 '主要问题：置信度高的病例是否更容易答对，以及这种关系在更换模型后是否更强。720例×8次全部重新生成；无Agent、无检索。生成采样沿用旧实验，包括presence_penalty=1.5。\n',
 '**比较限制：生成模型和参考裁判均发生变化。以下相关性差异是描述性比较，不能单独归因于生成模型能力。** 原Qwen3.5修订结果保持不变。\n',
 '每例先对有效置信度取均值、对有效正确性标签计算判对率，再计算病例级Pearson和Spearman。主表每项取两模型均有测量的相同病例交集；附表记录8次全部齐全子集与同回答内置信度/标签匹配的敏感性分析。缺失不填0。Δr区间用同一批病例索引配对bootstrap10000次。\n',
 '|指标|共同病例N|9B Pearson|27B Pearson|Δr及95%区间|9B Spearman|27B Spearman|\n|---|---:|---:|---:|---|---:|---:|']
 for r in table:
  v=r['matched_cases']['available'];ci=(v.get('paired_case_bootstrap_95')or{}).get('pearson_delta');interval='—'if not ci else f"[{ci['low']:.4f}, {ci['high']:.4f}]"
  md.append(f"|{r['name']}|{v['n_cases']}|{f(v['qwen35']['pearson_r'])}|{f(v['qwen38']['pearson_r'])}|{f(v['delta_pearson'])} {interval}|{f(v['qwen35']['spearman_rho'])}|{f(v['qwen38']['spearman_rho'])}|")
 md+=['\n区间没有为13项方法的差异作多重比较校正，作为探索性结果解释。相关不代表因果；高相关也不保证高置信错误风险低。\n',
  f"\n标签覆盖：9B {old_summary['labeled_answers']}/5760，27B {new_summary['labeled_answers']}/5760。各自裁判下判对率：9B {old_summary['accuracy_on_labeled']:.2%}，27B {new_summary['accuracy_on_labeled']:.2%}。这些是描述性背景，并非共同裁判下的准确率比较。\n",
  '\n每项两幅图使用相同的共同病例与坐标范围，直线为含截距OLS；圆点为8次测量与8标签均齐全，三角为部分缺失。新模型独立图表另含病例bootstrap回归区间、回答级AUROC、Brier/ECE等补充指标。\n']
 for r in table:md.append(f"\n### {r['name']}\n\n![{r['name']}]({plots/r['method']}.png)\n")
 md.append(f'\n原模型：[修订实验]({baseline})；新模型：[全部结果]({root}/results.json)；新模型[相关性图表]({root}/analysis/all720/correlations/report.html)。\n')
 (out/'report.md').write_text('\n'.join(md),encoding='utf-8')
 import html
 body='<h1>Qwen3.8-27B vs Qwen3.5-9B：置信度与正确率</h1><p>'+html.escape(caveat)+'</p><p><a href="report.md">完整Markdown报告</a> · <a href="correlations_comparison.json">配对相关统计与敏感性分析</a></p>'
 for r in table:body+='<h2>'+html.escape(r['name'])+'</h2><img style="width:100%;max-width:1100px" src="plots/'+r['method']+'.png">'
 (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>跨模型相关性对比</title><body style="max-width:1150px;margin:30px auto;font:16px/1.8 system-ui">'+body+'</body>')
 assert all(sha(p)==h for p,h in checks.items())
 save(out/'validation.json',{'source_files_unchanged':True,'model_calls':0,'methods':len(table)})
 return out/'report.html'
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--baseline',type=Path,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--plots-module',type=Path,required=True);a=p.parse_args()
 print(run(a.baseline.resolve(),a.root.resolve(),a.out.resolve(),a.plots_module.resolve()))
