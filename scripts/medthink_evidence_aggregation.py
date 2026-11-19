"""Frozen ninth-tool experiment, reusing the original 500-case UI and scoring path."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
from ama.evidence_aggregation_tools import EvidenceAggregationApp, NAME, GUIDANCE

ORIGINAL_CASE=base.run_case
ORIGINAL_JUDGE=base.load_judge


def load_judge(root):
    judge=ORIGINAL_JUDGE(root)
    judge.GENERATION={**judge.GENERATION,'max_tokens':32768}
    return judge


def run_case(root,case,dataset,manifest,judge):
    value=ORIGINAL_CASE(root,case,dataset,manifest,judge)
    trace=Path(value['run_dir'])/'trace.jsonl'
    events=[json.loads(line) for line in trace.read_text().splitlines()]
    calls=[e for e in events if e['kind']=='tool_call' and e['name']==NAME]
    outcomes=[e for e in events if e['kind']=='tool_result' and e.get('name')==NAME]
    value['aggregation']={'calls':len(calls),'results':len(outcomes),
        'errors':sum(e.get('status')=='error' for e in outcomes),
        'statuses':[(e.get('metadata') or {}).get('response',{}).get('status') for e in outcomes],
        'unforced_protocol_compliance':bool(calls)}
    folder=root/'cases'/case['case_id']
    base.write_json(folder/'result.json',value)
    (folder/'result.sha256').write_text(base.sha(folder/'result.json')+'\n')
    return value


def prepare(root,project,workspace,workers):
    manifest=base.prepare(root,project,500,'http://127.0.0.1:18201,http://127.0.0.1:18301',workers)
    root=Path(root).resolve();project=Path(project).resolve();workspace=Path(workspace).resolve()
    shutil.copy2(__file__,root/'snapshot/scripts'/Path(__file__).name)
    for i,port in enumerate((18202,18302)):
        path=root/f'ama-{i}.json';config=base.read(path)
        config['evidence_aggregation_service']={'base_url':f'http://127.0.0.1:{port}'}
        base.write_json(path,config)
        if i==0:base.write_json(root/'ama.json',config)
    for name in ['evidence_aggregator.py','evidence_aggregation_service.py']:
        target=root/'snapshot/server'/name;target.parent.mkdir(exist_ok=True)
        shutil.copy2(workspace/'modality-confidence-experts'/name,target)
    manifest.update({
        'experiment_profile':'eight visual confidence experts + EvidenceAggregator; one autonomous trajectory per case',
        'effective_tools':list(base.EXPERT_TOOL_NAMES)+[NAME],
        'aggregation_guidance':GUIDANCE,
        'aggregation_service_endpoints':['http://127.0.0.1:18202','http://127.0.0.1:18302'],
        'judge_max_tokens':32768,
        'judge_revision':'Same prompt/schema/sampling as controls; max_tokens=32768. Same-model judge; raw and strict diagnosis-only F1 retained.',
        'occupancy_policy':'OFF during actual batch inference; finite watcher restores canonical occupancy after all actual GPU work is idle.',
        'evaluation_design':{
            'requested_comparison':'Same original first 500 cases, one trajectory each; compare existing direct VLM and no-confidence Agent controls.',
            'selection_warning':'These 500 test cases have already been inspected in exploratory analyses. This is not an untouched confirmatory validation set. No case-specific instructions or labels enter generation.',
            'optimization_rule':'Freeze this version before generation. Further changes use separate development data; do not tune thresholds/prompts to this batch and call it confirmatory significance.',
            'tests':'Paired success counts, exact McNemar, case bootstrap intervals for pass@1 and F1; report all cases and failures, no outcome filtering.'},
        'config_sha256':base.sha(root/'ama.json'),
        'gateway_config_sha256':{f'ama-{i}.json':base.sha(root/f'ama-{i}.json') for i in range(2)},
        'snapshot_sha256':base.tree(root/'snapshot')})
    base.write_json(root/'experiment.json',manifest)
    return manifest


def run(root):
    base.WebApp=EvidenceAggregationApp
    base.load_judge=load_judge
    base.run_case=run_case
    base.run(root)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--project',type=Path,default=Path.cwd())
    p.add_argument('--workspace',type=Path,default=Path('/Users/rongcanpei/Documents/ChatGPT/agent-GPU'))
    p.add_argument('--workers',type=int,default=64)
    a=p.parse_args()
    if a.action=='prepare':
        m=prepare(a.out,a.project,a.workspace,a.workers)
        print(json.dumps({'root':str(a.out.resolve()),'cases':m['case_count'],'effective_tools':m['effective_tools'],'workers':m['workers']}))
    else:run(a.out)
