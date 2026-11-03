"""Episode-scoped tools using AMA's existing ToolResult/evidence mechanism."""
import hashlib
import json
import math
import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler
from ama.tools import Tool, ToolResult

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None

def make_tools(dataset_dir, episode_id):
    mapping = json.loads(Path(os.environ['MRI_EPISODE_MAP']).read_text())
    scope = mapping[episode_id]
    if (not isinstance(scope,dict) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',scope.get('case_id',''))
        or not isinstance(scope.get('sequence_ids'),list) or not scope['sequence_ids']
        or any(not isinstance(s,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,64}',s) for s in scope['sequence_ids'])):
        raise ValueError('invalid_episode_scope')
    base = os.environ.get('MRI_SERVICE_URL','http://127.0.0.1:8093').rstrip('/')
    url = urlsplit(base)
    if url.scheme not in {'http','https'} or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('invalid_service_url')
    token = os.environ.get('MRI_TOKEN') or Path(os.environ['MRI_TOKEN_FILE']).read_text().strip()
    opener = build_opener(ProxyHandler({}), NoRedirect())
    owned = set()
    cache = Path(os.environ.get('MRI_PREVIEW_DIR','/tmp/ama-mri-previews')).resolve()
    def call(path, payload=None, binary=False):
        req = Request(base+path, data=None if payload is None else json.dumps(payload).encode(),
            headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        limit = 4*1024*1024 if binary else 65536
        with opener.open(req, timeout=15) as response:
            raw = response.read(limit+1)
        if len(raw)>limit: raise ValueError('response_limit')
        return raw if binary else json.loads(raw)
    def guarded(fn):
        def handler(**kwargs):
            try: return fn(**kwargs)
            except HTTPError as e: return ToolResult(json.dumps({'error':'segmentation_http_error','http_status':e.code}))
            except (URLError,TimeoutError,OSError): return ToolResult('{"error":"segmentation_unavailable"}')
        # Tool.invoke uses signature binding; preserve the explicit function signature.
        import functools
        return functools.wraps(fn)(handler)
    @guarded
    def submit(sequence_id, task):
        if sequence_id not in scope['sequence_ids'] or task not in {'total_mr','liver_lesions_mr'}:
            raise ValueError('unauthorized_sequence_or_task')
        result = call('/jobs',dict(case_id=scope['case_id'],sequence_id=sequence_id,task=task))
        if not re.fullmatch(r'[0-9a-f]{32}',result.get('job_id','')) or result.get('status')!='queued':
            raise ValueError('invalid_job_response')
        owned.add(result['job_id'])
        return ToolResult(json.dumps(result))
    @guarded
    def status(job_id):
        if job_id not in owned: raise ValueError('unauthorized_job')
        result = call('/jobs/'+job_id)
        state = result.get('status')
        if state in {'queued','running','failed'}:
            return ToolResult(json.dumps({k:v for k,v in result.items() if k in {'status','stage','error_code'}}))
        if (state not in {'empty_mask','review_required'} or result.get('execution_status')!='completed'
            or result.get('task') not in {'total_mr','liver_lesions_mr'}
            or type(result.get('volume_ml')) not in (int,float) or not math.isfinite(result['volume_ml']) or result['volume_ml']<0
            or not isinstance(result.get('artifacts'),dict)):
            raise ValueError('invalid_completed_response')
        refs=[];images=[]
        allowed={'full.png','crop.png','liver.nii.gz','liver_lesions.nii.gz','crop.nii.gz'}
        for name, fingerprint in result['artifacts'].items():
            if name not in allowed or not isinstance(fingerprint,str) or not re.fullmatch(r'[0-9a-f]{64}',fingerprint):
                raise ValueError('invalid_artifact')
            refs.append('mri:'+job_id+':'+name)
            if name.endswith('.png'):
                raw=call('/jobs/'+job_id+'/artifacts/'+name,binary=True)
                if hashlib.sha256(raw).hexdigest()!=fingerprint: raise ValueError('artifact_hash_mismatch')
                from PIL import Image
                import io
                with Image.open(io.BytesIO(raw)) as img:
                    if img.format!='PNG' or max(img.size)>2048: raise ValueError('invalid_preview')
                    img.verify()
                cache.mkdir(parents=True,exist_ok=True,mode=0o700)
                path=cache/(job_id+'-'+name)
                path.write_bytes(raw);path.chmod(0o600);images.append(path)
        return ToolResult(json.dumps(result), images=images, evidence_ids=refs)
    return [Tool('mri_segment_submit',
        'Submit segmentation for an authorized MRI sequence. Returns job_id promptly; poll mri_segment_status later. No diagnosis.',
        {'type':'object','properties':{'sequence_id':{'type':'string','enum':scope['sequence_ids']},'task':{'type':'string','enum':['total_mr','liver_lesions_mr']}},'required':['sequence_id','task'],'additionalProperties':False},submit),
        Tool('mri_segment_status',
        'Read job status. Completed results include predicted volume in mL, previews and citeable evidence IDs. Empty prediction does not exclude disease; components are not true lesion counts.',
        {'type':'object','properties':{'job_id':{'type':'string'}},'required':['job_id'],'additionalProperties':False},status)]
