"""Freeze and preflight the authorized 50-case, three-metric depth study."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib
import json
import os
import shutil
import sys

HERE=Path(__file__).resolve().parent
REPO=HERE.parent
sys.path.insert(0,str(HERE))
R=importlib.import_module('run_metrics_v2')


def main():
    stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    study=Path(sys.argv[1]) if len(sys.argv)>1 else REPO/'runs/experiments'/f'medthink50_search_depth123_{stamp}'
    study.mkdir(parents=True,exist_ok=len(sys.argv)>1)
    baseline=R.DEFAULT_INPUT
    for line in (REPO/'.env').read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            key,value=line.split('=',1)
            os.environ.setdefault(key.strip(),value.strip().strip('\"\''))
    R.configure_proxy('http://127.0.0.1:13678')
    cfg=R.read(REPO/'ama.json')['models']['qwen35']
    R.save(study/'model_config.json',{'models':{'qwen35':cfg}})
    args=['--input-experiment',str(baseline),'--config',str(study/'model_config.json'),
          '--metrics','answer_concentration','evidence_sufficiency','oracle_similarity',
          '--depths','1','2','3','--limit','50','--repeats','1','--baseline-group','full_tools',
          '--workers','8','--max-inflight','32','--output',str(study/'run')]
    plan,rows=R.load_plan(R.parser().parse_args(args))
    execution=study/'execution'
    if execution.exists():
        execution.rename(study/('execution_preflight_revision_'+stamp))
        if (study/'execution_checksums.json').exists():
            (study/'execution_checksums.json').rename(study/('execution_preflight_revision_'+stamp+'.json'))
    for path in list((REPO/'src/ama').rglob('*.py'))+[HERE/name for name in
            ('metrics_v2.py','block_search_v2.py','run_metrics_v2.py','oracle_metric_v2.py')]:
        target=execution/path.relative_to(REPO)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    checks={str(p.relative_to(execution)):R.digest(p) for p in execution.rglob('*.py')}
    R.save(study/'execution_checksums.json',checks)
    scored=baseline/'rescoring/parser_v3_20261023T083520Z/results.json'
    scores=R.read(scored)
    frozen_baseline=[]
    original_checks={}
    for row in scores:
        path=baseline/'groups'/row['group']/row['case_id']/f'repeat-{row["repeat"]:02d}'/'result.json'
        checksum=R.digest(path)
        if checksum != path.with_name('result.sha256').read_text().strip():
            raise ValueError(f'Baseline checksum mismatch: {path}')
        original_checks[str(path)]=checksum
        frozen_baseline.append({k:row[k] for k in ('group','case_id','repeat','f1','prediction','reference','failure')})
    R.save(study/'baseline_results.json',frozen_baseline)
    R.save(study/'baseline_source_checksums.json',{'scored_results':{'path':str(scored),'sha256':R.digest(scored)},
                                                 'original_results':original_checks})
    R.save(study/'plan.json',plan)
    R.save(study/'command.json',{'args':args,'python':str(REPO/'.venv/bin/python'),
           'entry':str(execution/'search-depth/run_metrics_v2.py'),'study':str(study)})
    trace=R.Trace(study/'preflight'/stamp)
    fake=R.Provider('qwen35',cfg,plan['base_urls'],trace,max_inflight=4)
    validated=[]
    for case in plan['case_ids']:
        image_paths=R.image_paths(baseline,rows[case])
        captured=plan['baseline_requests'][case]
        payload=R.read(captured['path'])['payload']
        env=R.Environment(fake,image_paths,plan['tools'],payload['messages'])
        if env.definitions!=payload['tools']:
            raise ValueError('Tool definition changed from baseline: '+case)
        if any(m['role'] not in ('system','user') for m in payload['messages']):
            raise ValueError('Unexpected initial history')
        encoded=json.dumps(payload['messages'])
        if 'image_url' in encoded or 'data:image' in encoded:
            raise ValueError('Main model input contains direct image pixels')
        validated.append({'case':case,'image_count':len(image_paths),'initial_request_sha256':captured['sha256']})
    R.save(study/'input_validation.json',{'cases':validated,'case_count':len(validated),
           'baseline_original_sha256_verified':len(original_checks),'main_image_pixels':False,
           'exact_baseline_messages_and_tool_definitions':True})
    def test(endpoint):
        provider=R.Provider('qwen35',cfg,[endpoint],trace,max_inflight=1)
        response=provider.complete([{'role':'user','content':'Reply with exactly OK.'}],
            label='readiness/'+endpoint,overrides={'max_tokens':2048})
        if not response['message'].get('content'):
            raise ValueError('Readiness response has no final body')
        return {'endpoint':endpoint,'response':response}
    with ThreadPoolExecutor(max_workers=4) as executor:
        responses=list(executor.map(test,plan['base_urls']))
    embeddings=R.EmbeddingCache(plan['embed_url'])
    vectors=embeddings.vectors(['tuberculosis','asthma'],trace,'embedding-readiness')
    R.save(study/'preflight/validation.json',{'endpoints':responses,'embedding_dimensions':[len(v) for v in vectors],
           'status':'passed','not_in_450_experiment_results':True})
    latest=REPO/'local_data/aistudio/search_depth_study_latest.txt'
    latest.parent.mkdir(parents=True,exist_ok=True)
    latest.write_text(str(study)+'\n')
    print(json.dumps({'study':str(study),'jobs':plan['expected_jobs'],'preflight':'passed','workers':8,'max_inflight':32}))


if __name__=='__main__': main()
