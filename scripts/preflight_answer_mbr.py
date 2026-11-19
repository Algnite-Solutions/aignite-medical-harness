"""Two-host functional checks using existing development expert provenance."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.request
sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
from medthink_evidence_dropout_probe import policy

def run(control,out):
    control,out=Path(control).resolve(),Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    selected={}
    for trace in sorted(control.glob('cases/*/records/*/trace.jsonl')):
        for line in trace.read_text().splitlines():
            e=json.loads(line);meta=e.get('metadata',{})
            if e['kind']!='tool_result' or meta.get('status')!='completed':continue
            workflow='63360322' if ':18306' in meta.get('service_url','') else '63450194'
            if workflow in selected:continue
            original=meta.get('confidence_ablation',{}).get('original_tool_text')
            if not original:continue
            value=json.loads(original)
            initial=base.read(trace.parent/'initial_request.json')['payload']
            import re
            ids=[]
            for message in initial['messages']:
                if message['role']!='user':continue
                c=message['content'];parts=[c] if isinstance(c,str) else [p['text'] for p in c if p.get('type')=='text']
                for text in parts:ids.extend(re.findall(r'^image-[0-9]+(?=:)',text,re.M))
            row={k:value.get(k) for k in ('answer','analysis','confidence','image_ids','image_sha256','model','confidence_details','context_image_ids','context_image_sha256','image_context_sha256')}
            row.update(evidence_id='E1',source_request_id=value['request_id'],expert=e['name'],query=meta.get('query'))
            selected[workflow]={'session_id':'preflight-answer-mbr-'+workflow+'-'+value['request_id'],
                'evidence_ids':['E1'],'trusted_evidence':[row],'available_image_ids':list(dict.fromkeys(ids))}
    assert set(selected)=={'63450194','63360322'}
    base.write_json(out/'requests.json',selected);base.write_json(out/'progress.json',{'status':'prepared','completed':0,'expected':2,'active':{}})
    base.write_json(out/'launch.json',{'pid':os.getpid(),'command':[sys.executable,*sys.argv]})
    policy(out)
    cmd=['python3','/Users/rongcanpei/Documents/ChatGPT/agent-GPU/modality-confidence-experts/integration/restore_after_batch500.py',str(out)]
    p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=(out/'restore.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
    base.write_json(out/'restoration_launch.json',{'pid':p.pid,'command':cmd})
    def work(workflow):
        port=18207 if workflow=='63450194' else 18307;request=selected[workflow]
        op=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/aggregate-evidence',data=json.dumps(request).encode(),headers={'Content-Type':'application/json'})
        with op.open(req,timeout=900) as response:result=json.load(response)
        base.write_json(out/f'response_{workflow}.json',result)
        assert result['valid_reviews']>=1 and result['review_budget']==4
        valid=[r for r in result['reviews'] if r['status']=='completed']
        assert len({r['request_id'] for r in valid})==len(valid)
        for review in valid:
            body=review['full_result'];assert body['trace']['reasoning_content'] and body['confidence'] is not None
            assert body['model_config']['chat_template_kwargs']['enable_thinking'] is True
            assert body['confidence_details']['target']=='Correctness of this independently generated complete case diagnosis'
        return workflow,{'version':result['version'],'valid_reviews':result['valid_reviews'],'selected':result['selected'],
            'sample_targets_aligned':True,'actual_reasoning_recorded':True,'weighted_choice':result['selected'],
            'uniform_choice':result['uniform_ablation']['selected'],'aggregation_id':result['aggregation_id']}
    rows={}
    try:
        with ThreadPoolExecutor(2) as pool:
            for f in as_completed([pool.submit(work,w) for w in selected]):
                key,value=f.result();rows[key]=value;base.write_json(out/'summary.json',rows)
                base.write_json(out/'progress.json',{'status':'completed' if len(rows)==2 else 'running','completed':len(rows),'expected':2,'active':{}})
        print(json.dumps(rows,ensure_ascii=False))
    except Exception as exc:
        base.write_json(out/'progress.json',{'status':'failed','completed':len(rows),'expected':2,'active':{},'error':str(exc)});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--control',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.control,a.out)
