"""Complete-only, paired read-only analysis of decision probes."""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import unicodedata
from report_evidence_aggregation import compare

def read(p):return json.loads(Path(p).read_text())
def normalized(v):return ' '.join(unicodedata.normalize('NFKC',v or '').casefold().split())

def analyze(root):
    root=Path(root).resolve();p=read(root/'progress.json');m=read(root/'manifest.json')
    if p['status']!='completed' or p['completed']!=m['expected']:raise ValueError('Do not select parameters from partial results')
    rows=read(root/'results.json');groups={name:{r['case_id']:r for r in rows if r['variant']==name} for name in m['variants']}
    assert all(len(g)==m['cases'] for g in groups.values());keys=sorted(set.intersection(*(set(v) for v in groups.values())))
    conflicts=[];identical=0
    for k in keys:
        a,b=[groups[n][k] for n in m['variants']]
        if normalized(a['prediction'])==normalized(b['prediction']):
            identical+=1
            if a['judge']['score']!=b['judge']['score']:
                conflicts.append({'case_id':k,'predictions':[a['prediction'],b['prediction']],'raw_judgments':[a['judge'],b['judge']]})
    summary={}
    for name,items in groups.items():
        v=list(items.values());errors=Counter();citations=0
        for result in root.glob('cases/*/'+name+'/proposals.json'):
            for proposal in read(result):
                if proposal.get('error'):errors[proposal['error']]+=1
                elif proposal.get('parsed',{}).get('unverified_citation_ids'):citations+=1
        summary[name]={'cases':len(v),'correct':sum(r['judge']['score'] for r in v),
            'selected_diagnosis_correctness':sum(r['judge']['score'] for r in v)/len(v),
            'mean_f1':sum(r['f1'] for r in v)/len(v),'judge_status':dict(Counter(r['judge']['status'] for r in v)),
            'invalid_proposals':sum(r['invalid_proposals'] for r in v),'proposal_errors':dict(errors),
            'valid_diagnosis_with_unverified_citation':citations}
    paired=compare(groups[m['variants'][0]],groups[m['variants'][1]])
    wire_usage=Counter();finishes=Counter();wire_count=0
    for path in root.glob('wire/*/response.json'):
        raw=read(path);wire_count+=1
        for k in ('prompt_tokens','completion_tokens','reasoning_tokens'):wire_usage[k]+=raw.get('usage',{}).get(k) or 0
        finishes[raw['choices'][0].get('finish_reason')]+=1
    sources={str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in root.glob('cases/*/*/result.json')}
    result={'version':m.get('version','text-only-evidence-dropout-v1'),'cases':m['cases'],'summary':summary,
        'paired_fixed_state_comparison':paired,'identical_selected_diagnoses':identical,'identical_prediction_judge_conflicts':conflicts,
        'unique_proposal_and_clustering_responses':wire_count,'generation_wire_tokens':dict(wire_usage),'generation_finish_reasons':dict(finishes),
        'interpretation':'Conditional development diagnostic on already acquired observations, NOT end-to-end Agent pass@1 and NOT independent validation. Costs include four diagnostic proposals per condition, not one completion. Do not claim confidence improves the Agent from this alone.',
        'judge_conflicts_policy':'Retain original judgments. If identical predictions disagree, use one common blinded adjudication for both before making an efficacy claim; no diagnostic regeneration.',
        'result_file_sha256':sources}
    out=root/'analysis';out.mkdir(exist_ok=True);(out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({k:result[k] for k in ('version','cases','summary','identical_selected_diagnoses','identical_prediction_judge_conflicts')},ensure_ascii=False))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();analyze(a.out)
