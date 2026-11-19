#!/usr/bin/env python3
"""Audit the fixed 71 retrieval-using pairs without model or network requests."""
from pathlib import Path
from datetime import datetime,timezone
from collections import Counter,defaultdict
import csv,hashlib,json,random,shutil,statistics
from scripts.compare_medthink_matched import metrics,quantile


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root):
 root=Path(root).resolve();parent=root/'analyses/matched_tools_comparison_20261023T092921Z'
 pairs=[p for p in json.loads((parent/'paired_results.json').read_text()) if p['full_tools_used_pubmed']]
 assert len(pairs)==71
 parents=json.loads((parent/'source_checksums.json').read_text())
 logs=[];enriched=[];hashes={};by=defaultdict(list)
 for pair in pairs:
  pair=dict(pair)
  for group in ['full_tools','without_pubmed']:
   source=pair[group+'_source'];path=root/source
   assert sha(path)==parents[source]==path.with_name('result.sha256').read_text().strip()
   hashes[source]=sha(path)
  source=root/pair['full_tools_source'];result=json.loads(source.read_text())
  attempt=source.parent/result['attempts'][-1]['directory'];trace=next((attempt/'records').glob('*/trace.jsonl'))
  expected=json.loads((attempt/'checksums.json').read_text())[str(trace.relative_to(attempt))]
  assert sha(trace)==expected;hashes[str(trace.relative_to(root))]=expected
  events=[json.loads(line) for line in trace.read_text().splitlines()]
  calls={e['tool_call_id']:e for e in events if e['kind']=='tool_call' and e.get('name')=='pubmed_search'}
  returned=[e for e in events if e['kind']=='tool_result' and e.get('name')=='pubmed_search']
  assert len(calls)==len(returned)>0
  counters=Counter();unique_pmids=set();total_ms=0
  for event in returned:
   call=calls[event['tool_call_id']];data=json.JSONDecoder().raw_decode(event['content'].lstrip())[0]
   args=json.loads(call['arguments']);meta=event.get('metadata') or {}
   error=data.get('error') if isinstance(data,dict) else None
   failed=bool(event.get('status')=='error' or meta.get('status')=='error' or error)
   articles=data if isinstance(data,list) else []
   kind='error' if failed else 'nonempty_results' if articles else 'empty_results'
   counters[kind]+=1;total_ms+=event.get('duration_ms') or 0
   references=[{k:a.get(k) for k in ['pmid','title','url','year']} for a in articles]
   unique_pmids.update(str(a['pmid']) for a in articles if a.get('pmid'))
   logs.append({'case_id':pair['case_id'],'repeat':pair['repeat'],'trace':str(trace.relative_to(root)),
    'step':event.get('step'),'tool_call_id':event['tool_call_id'],'query':args.get('query'),
    'status':kind,'error':error,'detail':data.get('detail') if isinstance(data,dict) else None,
    'query_issues':data.get('query_issues') if isinstance(data,dict) else None,
    'articles_returned':len(articles),'references':references,'duration_ms':event.get('duration_ms')})
  classification='retrieved_nonempty_results' if counters['nonempty_results'] else 'no_results_with_errors' if counters['error'] else 'empty_results_only'
  pair.update(pubmed_calls=len(returned),pubmed_nonempty_calls=counters['nonempty_results'],
   pubmed_empty_calls=counters['empty_results'],pubmed_error_calls=counters['error'],
   pubmed_unique_pmids=len(unique_pmids),pubmed_tool_seconds=total_ms/1000,
   retrieval_status=classification)
  enriched.append(pair);by[pair['case_id']].append(pair)
 cases=[{'case_id':case,'reference':pp[0]['reference'],'repeats':[p['repeat'] for p in pp],**metrics(pp)} for case,pp in sorted(by.items())]
 rng=random.Random(20261023);boot=[]
 for _ in range(20000):
  sample=rng.choices(cases,k=len(cases))
  boot.append(sum(c['difference']*c['paired_runs'] for c in sample)/sum(c['paired_runs'] for c in sample))
 ranked=sorted(cases,key=lambda c:c['difference']*c['paired_runs'],reverse=True)
 def without_cases(ids):return metrics([p for p in enriched if p['case_id'] not in ids])
 summary={'created_at':datetime.now(timezone.utc).isoformat(),'parent_comparison':str(parent),
  'selection':'Exactly the 71 full-tools runs that invoked pubmed_search in the earlier fixed 157-pair snapshot. Match without-PubMed by case_id and repeat index; do not include later completed runs.',
  'parser_version':'final_diagnosis_markdown_v3','paired':metrics(enriched),
  'case_equal_weight':{'cases':len(cases),'full_tools_mean_f1':statistics.mean(c['full_tools_mean_f1'] for c in cases),
   'without_pubmed_mean_f1':statistics.mean(c['without_pubmed_mean_f1'] for c in cases),
   'difference':statistics.mean(c['difference'] for c in cases),
   'full_higher_cases':sum(c['difference']>1e-12 for c in cases),
   'without_higher_cases':sum(c['difference']< -1e-12 for c in cases),
   'equal_cases':sum(abs(c['difference'])<=1e-12 for c in cases)},
  'cluster_bootstrap':{'unit':'case_id, retain all selected repeats within sampled case','resamples':20000,'seed':20261023,
   'difference_percentile_95_ci':[quantile(boot,.025),quantile(boot,.975)]},
  'current_tp1_only':metrics([p for p in enriched if p['both_generated_under_current_tp1']]),
  'retrieval_run_subgroups':{kind:metrics([p for p in enriched if p['retrieval_status']==kind]) for kind in ['retrieved_nonempty_results','empty_results_only','no_results_with_errors']},
  'pubmed_call_counts':dict(Counter(e['status'] for e in logs)),
  'pubmed_tool_seconds':{'median_per_selected_run':statistics.median(p['pubmed_tool_seconds'] for p in enriched),'mean_per_selected_run':statistics.mean(p['pubmed_tool_seconds'] for p in enriched)},
  'largest_positive_contributors':ranked[:5],
  'sensitivity_excluding_largest_positive_case':{'excluded':ranked[0]['case_id'],'metrics':without_cases({ranked[0]['case_id']})},
  'sensitivity_excluding_two_largest_positive_cases':{'excluded':[c['case_id'] for c in ranked[:2]],'metrics':without_cases({c['case_id'] for c in ranked[:2]})},
  'caveat':'Descriptive association only: retrieval was self-selected by the model; trajectories and random samples differ across arms. Positive token F1 differences do not independently establish clinical correctness or a causal retrieval benefit.',
  'model_calls':0,'network_calls':0,'original_results_modified':False}
 out=root/'analyses'/('actual_pubmed_71_comparison_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'));out.mkdir(parents=True)
 for name,data in [('summary.json',summary),('paired_results.json',enriched),('per_case.json',cases),('pubmed_calls.json',logs),('source_checksums.json',hashes)]:
  (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
 with (out/'paired_results.csv').open('w',newline='') as f:
  keys=['case_id','repeat','reference','full_tools_f1','without_pubmed_f1','difference','retrieval_status','pubmed_calls','pubmed_nonempty_calls','pubmed_empty_calls','pubmed_error_calls','full_tools_prediction','without_pubmed_prediction']
  w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(enriched)
 for name,digest in hashes.items():assert sha(root/name)==digest
 shutil.copy2(__file__,out/'analysis_source.py')
 (out/'checksums.json').write_text(json.dumps({p.name:sha(p) for p in out.iterdir() if p.is_file()},indent=2)+'\n')
 (out.parent/'actual_pubmed_71_comparison_latest.txt').write_text(str(out)+'\n')
 print(json.dumps({'output':str(out),**summary},ensure_ascii=False,indent=2))

if __name__=='__main__':run(Path(__file__).resolve().parents[1]/'runs/experiments/medthink50_avg8_20261023_152853')
