#!/usr/bin/env python3
"""Freeze and compare matched saved case/repeat results; no model requests."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import shutil
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, p):
    x=sorted(values)
    h=(len(x)-1)*p
    i=int(h)
    return x[i]+(x[min(i+1,len(x)-1)]-x[i])*(h-i)


def metrics(pairs):
    if not pairs:
        return None
    full=statistics.mean(p['full_tools_f1'] for p in pairs)
    without=statistics.mean(p['without_pubmed_f1'] for p in pairs)
    return {'paired_runs':len(pairs),'cases':len({p['case_id'] for p in pairs}),
        'full_tools_mean_f1':full,'without_pubmed_mean_f1':without,'difference':full-without,
        'relative_difference':(full-without)/without if without else None,
        'full_tools_higher':sum(p['difference']>1e-12 for p in pairs),
        'without_pubmed_higher':sum(p['difference'] < -1e-12 for p in pairs),
        'equal':sum(abs(p['difference'])<=1e-12 for p in pairs)}


def compare(root, out=None):
    root=Path(root).resolve()
    scoring=Path((root/'rescoring/latest.txt').read_text().strip())
    raw=(scoring/'results.json').read_bytes()
    rows=json.loads(raw)
    config=json.loads((scoring/'manifest.json').read_text())
    assert sha(scoring/'frozen_scoring.py')==config['frozen_files_sha256']['frozen_scoring.py']
    spec=importlib.util.spec_from_file_location('comparison_scoring',scoring/'frozen_scoring.py')
    frozen=importlib.util.module_from_spec(spec);spec.loader.exec_module(frozen)
    groups={g:{(r['case_id'],r['repeat']):r for r in rows if r['group']==g}
            for g in ['full_tools','without_pubmed']}
    keys=sorted(groups['full_tools'].keys() & groups['without_pubmed'].keys())
    old=json.loads((root/'execution_revisions/four_replicas_20261023_155754/manifest.json').read_text())['preserved_results']
    pairs=[];sources={}
    for key in keys:
        originals={}
        for group in groups:
            row=groups[group][key]
            path=root/row['rescoring']['source_result']
            digest=sha(path)
            assert digest==row['rescoring']['source_sha256']==path.with_name('result.sha256').read_text().strip()
            source=json.loads(path.read_text());originals[group]=source
            revised=frozen.score({'answer':source.get('answer'),'status':source['status'],
                'reference':{'correct_answer_text':source['reference']},'error':source.get('error')})
            assert revised['prediction']==row['prediction'] and revised['failure']==row['failure']
            assert math.isclose(revised['f1'],row['f1'],abs_tol=1e-15)
            sources[str(path.relative_to(root))]=digest
        full,without=[groups[g][key] for g in ['full_tools','without_pubmed']]
        assert full['reference']==without['reference']
        pairs.append({'case_id':key[0],'repeat':key[1],'reference':full['reference'],
            'full_tools_f1':full['f1'],'without_pubmed_f1':without['f1'],
            'difference':full['f1']-without['f1'],
            'full_tools_prediction':full['prediction'],'without_pubmed_prediction':without['prediction'],
            'full_tools_failure':full['failure'],'without_pubmed_failure':without['failure'],
            'full_tools_used_pubmed':bool(full['attempts'][-1].get('tool_calls',{}).get('pubmed_search')),
            'both_generated_under_current_tp1':full['rescoring']['source_result'] not in old,
            'full_tools_source':full['rescoring']['source_result'],'without_pubmed_source':without['rescoring']['source_result']})
    manifest=json.loads((root/'experiment.json').read_text())
    by_case=defaultdict(list)
    for pair in pairs:by_case[pair['case_id']].append(pair)
    cases=[]
    for case,pp in sorted(by_case.items()):
        stats=metrics(pp)
        cases.append({'case_id':case,'reference':pp[0]['reference'],
            'matched_repeats':sorted(p['repeat'] for p in pp),**stats,
            'full_tools_predictions':{str(p['repeat']):p['full_tools_prediction'] for p in pp},
            'without_pubmed_predictions':{str(p['repeat']):p['without_pubmed_prediction'] for p in pp}})
    complete_k=0
    for k in range(1,manifest['repeats']+1):
        if all((case,i) in keys for case in manifest['case_ids'] for i in range(1,k+1)):
            complete_k=k
        else:
            break
    balanced=[p for p in pairs if p['repeat']<=complete_k]
    tp1=[p for p in pairs if p['both_generated_under_current_tp1']]
    rng=random.Random(20261023)
    deltas=[];macro_deltas=[]
    for _ in range(20000):
        sampled=rng.choices(cases,k=len(cases))
        deltas.append(sum(c['difference']*c['paired_runs'] for c in sampled)/sum(c['paired_runs'] for c in sampled))
        macro_deltas.append(statistics.mean(c['difference'] for c in sampled))
    ci=[quantile(deltas,.025),quantile(deltas,.975)]
    zero_case_ids={case for case,rr in defaultdict(list).items()}
    zero_case_ids=set()
    for case in manifest['case_ids']:
        rr=[r for (c,_),r in groups['without_pubmed'].items() if c==case]
        if len(rr)==8 and all(r['f1']==0 for r in rr):zero_case_ids.add(case)
    summary={'created_at':datetime.now(timezone.utc).isoformat(),'experiment':str(root),
        'parser_version':config['parser_version'],'input_derived_results_sha256':hashlib.sha256(raw).hexdigest(),
        'saved_counts':{g:len(r) for g,r in groups.items()},
        'matching_rule':'Same case_id and repeat index; use only keys completed in both groups. This index match aligns the evaluated subset, not the RNG seed or model trajectories.',
        'metric':'Existing corrected diagnosis token F1; errors remain 0 by the original rule. No model reruns or score-rule changes.',
        'all_matched':metrics(pairs),
        'case_equal_weight':{'cases':len(cases),'full_tools_mean_f1':statistics.mean(c['full_tools_mean_f1'] for c in cases),
            'without_pubmed_mean_f1':statistics.mean(c['without_pubmed_mean_f1'] for c in cases),
            'difference':statistics.mean(c['difference'] for c in cases),
            'full_tools_higher_cases':sum(c['difference']>1e-12 for c in cases),
            'without_pubmed_higher_cases':sum(c['difference']< -1e-12 for c in cases),
            'equal_cases':sum(abs(c['difference'])<=1e-12 for c in cases)},
        'balanced_prefix_all_50_cases':{'repeats_per_case':complete_k,'scores':metrics(balanced)},
        'current_tp1_only_matched':metrics(tp1),
        'fully_completed_avg8_matched_cases':sum(len(pp)==8 for pp in by_case.values()),
        'pubmed_invoked_in_full_tools':sum(p['full_tools_used_pubmed'] for p in pairs),
        'cluster_bootstrap':{'unit':'case_id; retain all matched repeat pairs within each resampled case','resamples':20000,'seed':20261023,
            'matched_pooled_difference_percentile_95_ci':ci,
            'case_equal_weight_difference_percentile_95_ci':[quantile(macro_deltas,.025),quantile(macro_deltas,.975)]},
        'without_pubmed_all8_zero_case_subset':{'cases':len(zero_case_ids),
            'with_nonzero_full_tools_score_in_any_completed_repeat':sum(any(p['full_tools_f1']>0 for p in by_case.get(c,[])) for c in zero_case_ids)},
        'caveats':['Incomplete group: these are provisional matched-subset means, not final avg@8.',
            'Completion-based selection may weight easier/faster repeats differently; the balanced first-k panel avoids differing case repeat counts.',
            'The earliest 44 full-tools results used TP=2; all without-PubMed results used TP=1. The TP=1-only matched panel excludes these 44 earlier full-tools results.',
            'One stochastic generated result per matched repeat index; no common seed was imposed. These comparisons do not establish a causal benefit of actually invoking PubMed.'],
        'model_calls':0,'original_results_modified':False}
    out=Path(out).resolve() if out else root/'analyses'/('matched_tools_comparison_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True,exist_ok=False)
    for name,data in [('summary.json',summary),('paired_results.json',pairs),('per_case.json',cases),('source_checksums.json',sources)]:
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    with (out/'per_case.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['case_id','reference','matched_repeats','full_tools_mean_f1','without_pubmed_mean_f1','difference'])
        for case in cases:w.writerow([case['case_id'],case['reference'],','.join(map(str,case['matched_repeats'])),case['full_tools_mean_f1'],case['without_pubmed_mean_f1'],case['difference']])
    for name,digest in sources.items():assert sha(root/name)==digest
    shutil.copy2(__file__,out/'analysis_source.py')
    (out/'checksums.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2)+'\n')
    (out.parent/'matched_tools_comparison_latest.txt').write_text(str(out)+'\n')
    return out,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    out,summary=compare(args.experiment,args.out)
    print(json.dumps({'output':str(out),**summary},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
