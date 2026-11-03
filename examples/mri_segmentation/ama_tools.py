"""Load with AMA --tools; IDs are scoped by an operator-owned episode mapping."""
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen
from ama.tools import Tool, ToolResult

def make_tools(dataset_dir, episode_id):
    mapping = json.loads(Path(os.environ['MRI_EPISODE_MAP']).read_text())
    scope = mapping[episode_id]
    base = os.environ.get('MRI_SERVICE_URL','http://127.0.0.1:8093').rstrip('/')
    token = os.environ['MRI_TOKEN']
    owned = set()
    def call(path, payload=None):
        req = Request(base+path, data=None if payload is None else json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        with urlopen(req, timeout=15) as response:
            raw = response.read(65537)
        if len(raw)>65536: raise ValueError('response_limit')
        return json.loads(raw)
    def submit(sequence_id, task):
        if sequence_id not in scope['sequence_ids']: raise ValueError('unauthorized_sequence')
        result = call('/jobs',dict(case_id=scope['case_id'],sequence_id=sequence_id,task=task))
        owned.add(result['job_id'])
        return ToolResult(json.dumps(result))
    def status(job_id):
        if job_id not in owned: raise ValueError('unauthorized_job')
        result = call('/jobs/'+job_id)
        refs = ['mri:'+job_id+':'+name for name in result.get('artifacts',{})]
        return ToolResult(json.dumps(result), evidence_ids=refs)
    return [Tool('mri_segment_submit','Submit MRI segmentation; no diagnosis.',
        {'type':'object','properties':{'sequence_id':{'type':'string','enum':scope['sequence_ids']},'task':{'type':'string','enum':['total_mr','liver_lesions_mr']}},'required':['sequence_id','task'],'additionalProperties':False},submit),
        Tool('mri_segment_status','Read segmentation status and authorized evidence references.',
        {'type':'object','properties':{'job_id':{'type':'string'}},'required':['job_id'],'additionalProperties':False},status)]
