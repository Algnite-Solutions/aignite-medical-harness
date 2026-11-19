"""Prepare a raw-image grounding diagnostic, development only."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import medthink_expert_pass1 as base
import medthink_evidence_dropout_probe as probe

WRAPPER='''"""All original image pixels are preserved in every evidence-ablation draw."""
from pathlib import Path
import hashlib,importlib.util,json,gzip
root=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('grounded_dropout_base',root/'evidence_dropout_base.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
sources=json.loads((root/'grounding_sources.json').read_text())
choose=b.choose;cluster_payload=b.cluster_payload
def parse_proposal(raw,allowed):
 value=json.loads(raw['choices'][0]['message']['content'])
 ids=value.get('supporting_evidence_ids',[])
 extra=[i for i in ids if isinstance(i,str) and i not in allowed] if isinstance(ids,list) else []
 # Keep a valid diagnosis when a citation has a typo, but never accept that
 # unmatched citation as verified grounding. Raw text and errors remain visible.
 parsed=b.parse_proposal(raw,list(allowed)+extra)
 parsed['supporting_evidence_ids']=[i for i in parsed['supporting_evidence_ids'] if i in allowed]
 if extra:parsed['unverified_citation_ids']=extra
 return parsed
def key(clinical,records):
 return hashlib.sha256(b.canonical({'clinical':clinical,'images':sorted({r['image_sha256'] for r in records})}).encode()).hexdigest()
def make_plan(clinical,records,**kwargs):
 meta=sources[key(clinical,records)];plans=b.make_plan(clinical,records,**kwargs)
 for p in plans:
  if p['sample']==0:
   p['evidence_ids']=[]
   for d in p['decisions']:d['included']=False
   p['anchor']='Original images and clinical input only; no expert reports'
  p['observation_evidence_ids']=list(p['evidence_ids'])
  p['evidence_ids'].extend(m['id'] for m in meta['images'])
  p['original_images_always_included']=[m['id'] for m in meta['images']]
 return plans
def proposal_payload(clinical,records,plan):
 meta=sources[key(clinical,records)];path=Path(meta['request_path'])
 raw=path.read_bytes()
 if hashlib.sha256(raw).hexdigest()!=meta['request_sha256']:raise ValueError('Original image request changed')
 original=json.loads(gzip.decompress(raw))['payload']
 parts=[p for m in original['messages'] if m['role']=='user' for p in m['content'] if p.get('type')=='image_url']
 if len(parts)!=len(meta['images']):raise ValueError('Original image count differs')
 payload=b.proposal_payload(clinical,records,plan)
 payload['messages'][0]['content']+=' Original images are also supplied. Compare reports with the pixels and explain any discrepancy.'
 content=[{'type':'text','text':payload['messages'][1]['content']}]
 for m,p in zip(meta['images'],parts):
  content.append({'type':'text','text':'Image evidence ID: '+m['id']+'; '+json.dumps(m['metadata'],ensure_ascii=False)})
  content.append(p)
 payload['messages'][1]['content']=content
 return payload
'''

def prepare(parent,out,wait_for):
    parent,out=Path(parent).resolve(),Path(out).resolve();probe.prepare(parent,out)
    shutil.copy2(__file__,out/'snapshot/scripts'/Path(__file__).name)
    snap=out/'snapshot';(snap/'evidence_dropout.py').rename(snap/'evidence_dropout_base.py')
    cases={x['case_id']:x for x in base.read(out/'cases.json')};sources={};byte_bounds=[]
    spec=probe.module(snap/'evidence_dropout_base.py','prepare_dropout')
    for job in base.read(out/'jobs.json'):
        case_id=job['case_id'];case=cases[case_id]
        path=parent/'arms/direct_vlm/cases'/case_id/'main-request-01/request.json.gz'
        raw=path.read_bytes();original=json.loads(gzip.decompress(raw))['payload']
        parts=[p for m in original['messages'] if m['role']=='user' for p in m['content'] if p.get('type')=='image_url']
        if len(parts)!=len(case['images']):raise ValueError('Image count mismatch')
        import base64
        for part,image in zip(parts,case['images']):
            data=base64.b64decode(part['image_url']['url'].split(',',1)[1],validate=True)
            assert hashlib.sha256(data).hexdigest()==image['sha256']
        key=hashlib.sha256(spec.canonical({'clinical':job['clinical'],'images':sorted({r['image_sha256'] for r in job['sources']})}).encode()).hexdigest()
        if key in sources:raise ValueError('Ambiguous source case key')
        response=base.read(path.with_name('response.json'))
        sources[key]={'case_id':case_id,'request_path':str(path),'request_sha256':base.sha(path),
            'baseline_prompt_tokens':response['usage']['prompt_tokens'],
            'images':[{'id':'image-'+str(m['index']),'sha256':m['sha256'],
                       'metadata':{k:m[k] for k in ('modality','sub_modality') if k in m}} for m in case['images']]}
        payload=spec.proposal_payload(job['clinical'],job['sources'],spec.make_plan(job['clinical'],job['sources'])[0])
        byte_bounds.append({'case_id':case_id,'new_full_text':payload['messages'][1]['content'],
                            'baseline_prompt_tokens':response['usage']['prompt_tokens']})
    base.write_json(snap/'grounding_sources.json',sources);(snap/'evidence_dropout.py').write_text(WRAPPER)
    base.write_json(out/'text_preflight_inputs.json',byte_bounds)
    manifest=base.read(out/'manifest.json');manifest.update(
        wait_for=str(Path(wait_for).resolve()) if wait_for else None,
        version='grounded-evidence-dropout-development-v1',
        interpretation='Development-only fixed-evidence diagnostic review, not end-to-end Agent pass@1. Both conditions always see ALL original case images and the original clinical input. Each has four proposals: one common raw-image-only anchor, plus three with confidence-conditioned report ablations or all reports. No reference diagnosis is visible. Original image bytes reused and SHA-verified from saved direct-VLM requests; no new download.',
        confidence_semantics='Scores control trust in observational reports, never removal of original image pixels. Different queries on the same source image share a draw.',
        snapshot_sha256=base.tree(snap),source_image_request_checksums={s['request_path']:s['request_sha256'] for s in sources.values()})
    base.write_json(out/'manifest.json',manifest)
    return {'root':str(out),'cases':len(cases),'expected_results':manifest['expected'],'source_image_requests_verified':len(sources)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--wait-for',type=Path)
    a=p.parse_args();print(json.dumps(prepare(a.parent,a.out,a.wait_for)))
