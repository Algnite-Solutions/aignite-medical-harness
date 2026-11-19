"""Offline matched-case difficulty/depth analysis; never calls a model or edits results."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def ranks(values):
    x=np.asarray(values,dtype=float)
    order=np.argsort(x,kind='stable'); result=np.empty(len(x),dtype=float)
    start=0
    while start<len(x):
        end=start+1
        while end<len(x) and x[order[end]]==x[order[start]]: end+=1
        result[order[start:end]]=(start+end-1)/2
        start=end
    return result


def spearman(x,y):
    if len(x)<3: return None
    a,b=ranks(x),ranks(y)
    a-=a.mean();b-=b.mean()
    denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(np.dot(a,b)/denominator) if denominator else None


def correlation(x,y,rng,bootstrap=5000,permutations=20000):
    x,y=np.asarray(x,float),np.asarray(y,float)
    rho=spearman(x,y)
    result={'n_cases':len(x),'spearman_rho':rho,'bootstrap_95_ci':None,'permutation_p_two_sided':None}
    if rho is None: return result
    a,b=ranks(x),ranks(y);a-=a.mean();b-=b.mean()
    order=np.argsort(rng.random((permutations,len(x))),axis=1)
    null=(a[order]@b)/(np.linalg.norm(a)*np.linalg.norm(b))
    result['permutation_p_two_sided']=float((1+np.count_nonzero(np.abs(null)>=abs(rho)-1e-12))/(1+permutations))
    samples=[]
    for _ in range(bootstrap):
        indices=rng.integers(0,len(x),len(x))
        value=spearman(x[indices],y[indices])
        if value is not None: samples.append(value)
    if samples: result['bootstrap_95_ci']=[float(v) for v in np.quantile(samples,[.025,.975])]
    result['valid_bootstrap_samples']=len(samples)
    return result


def holm(values):
    order=sorted(range(len(values)),key=lambda i:values[i] if values[i] is not None else 1)
    adjusted=[None]*len(values);previous=0.
    for rank,index in enumerate(order):
        if values[index] is not None:
            previous=max(previous,min(1.,values[index]*(len(values)-rank)))
            adjusted[index]=previous
    return adjusted


def mean_ci(values,rng,n=20000):
    x=np.asarray(values,float)
    if not len(x): return {'mean':None,'bootstrap_95_ci':None}
    means=x[rng.integers(0,len(x),(n,len(x)))].mean(axis=1)
    return {'mean':float(x.mean()),'bootstrap_95_ci':[float(v) for v in np.quantile(means,[.025,.975])]}


def analyze(plan,results,baseline,seed=20261025,bootstrap=20000,corr_bootstrap=5000,permutations=20000):
    rng=np.random.default_rng(seed)
    cases=plan['case_ids'];metrics=plan['metrics'];depths=plan['depths']
    expected={(j['metric'],j['depth'],j['case_id'],j['repeat']) for j in plan['jobs']}
    actual={(r['metric'],r['depth'],r['case_id'],r['repeat']) for r in results}
    if len(results)!=len(actual) or expected!=actual:
        raise ValueError('Final analysis requires every planned result exactly once')
    old=defaultdict(list)
    for row in baseline: old[(row['group'],row['case_id'])].append(row)
    by_case=[]
    for case in cases:
        full=old[('full_tools',case)];without=old[('without_pubmed',case)]
        if len(full)!=8 or len(without)!=8: raise ValueError('Expected original baseline avg@8')
        entry={'case_id':case,'baseline_full_avg8':sum(r['f1'] for r in full)/8,
               'baseline_without_pubmed_avg8':sum(r['f1'] for r in without)/8,
               'baseline_failure_count':sum(bool(r.get('failure')) for r in full)}
        for metric in metrics:
            for depth in depths:
                rows=[r for r in results if r['case_id']==case and r['metric']==metric and r['depth']==depth]
                score=sum(r['f1'] for r in rows)/plan['repeats']
                entry[f'{metric}_d{depth}']=score
                entry[f'{metric}_gain_d{depth}']=score-entry['baseline_full_avg8']
                entry[f'{metric}_failure_d{depth}']=sum(r['stop']!='final_answer' for r in rows)
            entry[f'{metric}_extra_d3_vs_d1']=entry[f'{metric}_d3']-entry[f'{metric}_d1']
            entry[f'{metric}_extra_d2_vs_d1']=entry[f'{metric}_d2']-entry[f'{metric}_d1']
            entry[f'{metric}_extra_d3_vs_d2']=entry[f'{metric}_d3']-entry[f'{metric}_d2']
            entry[f'{metric}_exploratory_best_depth']=max(depths,key=lambda d:entry[f'{metric}_d{d}'])
        by_case.append(entry)
    x=np.array([r['baseline_full_avg8'] for r in by_case])
    groups=[];primary=[];difficulty=[]
    positive=x[x>0];threshold=float(np.median(positive)) if len(positive) else 0
    bins=[('baseline_zero',x==0),('positive_lower_half',(x>0)&(x<=threshold)),('positive_upper_half',x>threshold)]
    for metric in metrics:
        extra=[r[f'{metric}_extra_d3_vs_d1'] for r in by_case]
        association=correlation(x,extra,rng,corr_bootstrap,permutations)
        primary.append({'metric':metric,'question':'Does lower original baseline avg@8 predict greater depth3-depth1 benefit?',
                        'expected_direction_for_hypothesis':'negative','association':association,
                        'depth3_minus_depth1':mean_ci(extra,rng,bootstrap),
                        'secondary_d2_vs_d1_rho':spearman(x,[r[f'{metric}_extra_d2_vs_d1'] for r in by_case]),
                        'secondary_d3_vs_d2_rho':spearman(x,[r[f'{metric}_extra_d3_vs_d2'] for r in by_case])})
        for depth in depths:
            y=[r[f'{metric}_d{depth}'] for r in by_case]
            gains=np.asarray(y)-x
            rows=[r for r in results if r['metric']==metric and r['depth']==depth]
            groups.append({'metric':metric,'depth':depth,'n_cases':len(cases),'repeats':plan['repeats'],
                'search_f1':mean_ci(y,rng,bootstrap),'gain_vs_full_tools_baseline':mean_ci(gains,rng,bootstrap),
                'failures':sum(r['stop']!='final_answer' for r in rows),
                'mean_model_requests':float(np.mean([r.get('model_requests',0) for r in rows])),
                'mean_total_tokens':float(np.mean([(r.get('usage') or {}).get('total_tokens',0) for r in rows])),
                'baseline_vs_gain_rho_descriptive_coupled':spearman(x,gains)})
            for label,mask in bins:
                difficulty.append({'metric':metric,'depth':depth,'difficulty_group':label,
                    'n_cases':int(mask.sum()),'baseline_mean':float(x[mask].mean()) if mask.any() else None,
                    'search_mean':float(np.asarray(y)[mask].mean()) if mask.any() else None,
                    'mean_gain':float(gains[mask].mean()) if mask.any() else None})
    adjusted=holm([p['association']['permutation_p_two_sided'] for p in primary])
    for row,p in zip(primary,adjusted): row['association']['holm_adjusted_p_across_three_metrics']=p
    complete=[r for r in by_case if r['baseline_failure_count']==0 and
              all(r[f'{m}_failure_d{d}']==0 for m in metrics for d in depths)]
    sensitivity={'n_cases':len(complete),'condition':'No baseline transport/format failure and all nine searches returned a final diagnosis',
        'associations':[{'metric':m,'rho':spearman([r['baseline_full_avg8'] for r in complete],
            [r[f'{m}_extra_d3_vs_d1'] for r in complete])} for m in metrics]}
    report={'status':'completed','cases':len(cases),'search_runs':len(results),'search_repeats':plan['repeats'],
        'baseline':'full_tools avg@8, unchanged corrected v3 scores','baseline_mean':float(x.mean()),
        'groups':groups,'primary_difficulty_depth_associations':primary,'difficulty_groups':difficulty,
        'positive_baseline_split_threshold':threshold,'complete_case_sensitivity':sensitivity,
        'seed':seed,'case_bootstrap_resamples':bootstrap,'correlation_bootstrap_resamples':corr_bootstrap,
        'permutations':permutations,
        'caveats':['New searches have one repeat per case, not avg@8; uncertainty is across these 50 sampled cases.',
          'Correlation of baseline B with gain S-B is mathematically coupled; primary analysis uses S3-S1 instead.',
          'Baseline token F1 is a difficulty proxy, affected by synonyms, specificity and failures; not clinical accuracy.',
          'Oracle uses gold for selection and is a labeled upper-bound comparison, not deployable test performance.',
          'Depth changes compute and tool trajectories; observed associations are exploratory, not causal or globally optimal.',
          'Old full_tools includes 44 TP2 runs then TP1; new searches use four H20 TP1 replicas.',
          'Best depth per case is an in-sample descriptive choice, not a validated adaptive-depth rule.']}
    return report,by_case


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def plots(report,rows,output,study):
    sys.path.insert(0,str(study/'analysis_dependencies'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=list(dict.fromkeys(g['metric'] for g in report['groups']))
    names={'answer_concentration':'Answer concentration','evidence_sufficiency':'Evidence sufficiency','oracle_similarity':'Oracle (gold similarity)'}
    fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
    for metric in metrics:
        groups=[g for g in report['groups'] if g['metric']==metric]
        means=np.array([g['search_f1']['mean'] for g in groups])
        ci=np.array([g['search_f1']['bootstrap_95_ci'] for g in groups])
        ax.errorbar([g['depth'] for g in groups],means,yerr=np.maximum(0,np.stack([means-ci[:,0],ci[:,1]-means])),marker='o',capsize=3,label=names[metric])
    ax.axhline(report['baseline_mean'],color='black',linestyle='--',label='Existing Agent baseline avg@8')
    ax.set(xlabel='Search depth',ylabel='Diagnosis token F1',xticks=[1,2,3],title='First 50 cases; one search per case and setting')
    ax.legend(fontsize=8);ax.grid(alpha=.2)
    for ext in ('png','pdf'): fig.savefig(output/f'depth_performance.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    x=np.array([r['baseline_full_avg8'] for r in rows])
    for ax,metric,item in zip(axes,metrics,report['primary_difficulty_depth_associations']):
        y=np.array([r[f'{metric}_extra_d3_vs_d1'] for r in rows])
        ax.scatter(x,y,alpha=.65,s=26)
        ax.axhline(0,color='gray',linewidth=.7)
        if np.ptp(x)>0:
            xx=np.linspace(x.min(),x.max(),100);ax.plot(xx,np.polyval(np.polyfit(x,y,1),xx),color='tab:red',linewidth=1)
        rho=item['association']['spearman_rho']
        ax.set(xlabel='Existing baseline avg@8',ylabel='F1(depth 3) - F1(depth 1)',
               title=names[metric]+('\nSpearman rho = '+f'{rho:.3f}' if rho is not None else '\nConstant or insufficient data'))
        ax.grid(alpha=.2)
    for ext in ('png','pdf'): fig.savefig(output/f'difficulty_depth_benefit.{ext}',dpi=180)
    plt.close(fig)
    ordered=sorted(rows,key=lambda row:row['baseline_full_avg8'])
    columns=[(m,d) for m in metrics for d in (1,2,3)]
    data=np.array([[row[f'{m}_gain_d{d}'] for m,d in columns] for row in ordered])
    fig,ax=plt.subplots(figsize=(10,11),layout='constrained')
    image=ax.imshow(data,cmap='RdBu',vmin=-1,vmax=1,aspect='auto')
    ax.set_xticks(range(9),[f'{names[m]} d={d}' for m,d in columns],rotation=45,ha='right',fontsize=8)
    ax.set_yticks(range(len(rows)),[r['case_id'].rsplit('-',1)[-1] for r in ordered],fontsize=6)
    ax.set(ylabel='Case (ordered by baseline avg@8, low to high)',title='Per-case search gain over the existing Agent baseline')
    fig.colorbar(image,ax=ax,label='Search F1 - baseline avg@8')
    for ext in ('png','pdf'):fig.savefig(output/f'per_case_gains.{ext}',dpi=180)
    plt.close(fig)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True,type=Path)
    args=parser.parse_args(argv);study=args.study.resolve()
    manifest=json.loads((study/'run/manifest.json').read_text());plan=manifest['plan']
    results=json.loads((study/'run/results.json').read_text())
    baseline=json.loads((study/'baseline_results.json').read_text())
    output=study/'analysis';output.mkdir(exist_ok=False)
    before={}
    for result in results:
        path=study/'run/jobs'/result['metric']/f'depth-{result["depth"]}'/result['case_id']/f'repeat-{result["repeat"]:02d}'/'result.json'
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if sha!=path.with_name('result.sha256').read_text().strip():raise ValueError('Search result checksum mismatch')
        before[str(path)]=sha
    sources=json.loads((study/'baseline_source_checksums.json').read_text())
    for path,expected in sources['original_results'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError('Original baseline result changed')
    report,rows=analyze(plan,results,baseline)
    save(output/'summary.json',report);save(output/'per_case.json',rows)
    for filename,values in [('per_case.csv',rows),('difficulty_groups.csv',report['difficulty_groups'])]:
        with (output/filename).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    plots(report,rows,output,study)
    text=['# 搜索深度与原始avg@8的探索性分析','',f'共{report["cases"]}例、{report["search_runs"]}次新搜索；新搜索每例仅1次。',
          '', '| Metric | Depth | Mean F1 | Gain vs baseline | Failures |','|---|---:|---:|---:|---:|']
    for group in report['groups']:
        text.append(f'| {group["metric"]} | {group["depth"]} | {group["search_f1"]["mean"]:.6f} | {group["gain_vs_full_tools_baseline"]["mean"]:+.6f} | {group["failures"]} |')
    text.extend(['','主要检验：原始baseline avg@8与depth3-depth1的相关性。负相关与“更难病例更受益于深搜”的设想方向一致，但不证明因果。',''])
    for item in report['primary_difficulty_depth_associations']:
        text.append(f'- {item["metric"]}: '+json.dumps(item['association'],ensure_ascii=False))
    text.extend(['','解释边界：']+['- '+c for c in report['caveats']])
    (output/'REPORT.md').write_text('\n'.join(text)+'\n')
    save(output/'source_checksums.json',before)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==v for p,v in before.items())
    save(output/'checksums.json',{str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()})
    print(json.dumps({'status':'completed','analysis':str(output),'search_runs':len(results),'baseline_files_verified':len(sources['original_results'])}))


if __name__=='__main__':main()
