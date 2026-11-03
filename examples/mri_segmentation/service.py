"""Single-process bounded worker. Run exactly one uvicorn worker."""
import hmac
import json
import os
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from queue import Queue, Full
from typing import Literal
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from .core import TASKS, PROTOCOL, digest, resolve, load, cache_key, measure

class Request(BaseModel):
    model_config = ConfigDict(extra='forbid')
    case_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    sequence_id: str = Field(pattern=r'^[A-Za-z0-9_-]{1,64}$')
    task: Literal['total_mr', 'liver_lesions_mr']


def create_app(root, output, manifest, token, weights_hash, runner=None):
    if len(token) < 32 or len(weights_hash) != 64:
        raise ValueError('token_or_weights_fingerprint_invalid')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    queue = Queue(maxsize=2)
    jobs = {}
    lock = threading.Lock()
    app = FastAPI()

    @app.middleware('http')
    async def bound_body(request, call_next):
        from starlette.responses import JSONResponse
        if request.method == 'POST':
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > 4096:
                    return JSONResponse({'detail':'body_limit'}, status_code=413)
            request._body = bytes(body)
        return await call_next(request)


    def auth(authorization: str = Header(default='')):
        if not hmac.compare_digest(authorization, 'Bearer '+token):
            raise HTTPException(401, 'unauthorized')

    def predict(source, directory, task):
        args = [sys.executable, '-m', 'examples.mri_segmentation.infer', str(source), str(directory), task]
        subprocess.run(args, check=True, timeout=3600, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def worker():
        while True:
            job, request, entry, source = queue.get()
            directory = output/job
            stage = 'input'
            try:
                with lock: jobs[job] = {'status':'running'}
                directory.mkdir()
                snapshot = directory/'input.nii.gz'
                shutil.copyfile(source, snapshot)
                load(snapshot)
                source_hash = digest(snapshot)
                key = cache_key(source_hash, request.task, weights_hash, entry['sequence'])
                cached = output/('cache-'+key+'.json')
                if cached.exists():
                    result = json.loads(cached.read_text())
                    if all((output/result['artifact_job']/name).is_file() and digest(output/result['artifact_job']/name)==value for name,value in result['artifacts'].items()):
                        with lock: jobs[job] = result
                        continue
                stage = 'prediction'
                (runner or predict)(snapshot, directory, request.task)
                stage = 'geometry_and_measurement'
                mask = directory/(TASKS[request.task]+'.nii.gz')
                result = measure(snapshot, mask, directory)
                result.update(task=request.task, target=TASKS[request.task], source_sha256=source_hash,
                    sequence=entry['sequence'], protocol=PROTOCOL, weights_sha256=weights_hash,
                    artifact_job=job, execution_status='completed')
                names = [mask.name,'full.png'] + (['crop.png','crop.nii.gz'] if result['crop_bounds'] else [])
                result['artifacts'] = {name:digest(directory/name) for name in names}
                (directory/'provenance.json').write_text(json.dumps(result))
                temporary = cached.with_suffix('.tmp')
                temporary.write_text(json.dumps(result)); temporary.replace(cached)
                with lock: jobs[job] = result
            except Exception:
                with lock: jobs[job] = {'status':'failed','stage':stage,'error_code':'processing_failed'}
            finally:
                (directory/'input.nii.gz').unlink(missing_ok=True)
                queue.task_done()

    threading.Thread(target=worker, daemon=True).start()

    @app.get('/health')
    def health():
        return {'status':'ok','modality':'MR','tasks':list(TASKS),'gpu_concurrency':1}

    @app.post('/jobs', status_code=202)
    def submit(request: Request, authorization: str = Header(default='')):
        auth(authorization)
        entry = manifest.get(request.case_id, {}).get(request.sequence_id)
        if not entry or entry.get('modality') != 'MR' or not entry.get('sequence'):
            raise HTTPException(422, 'unsupported_series')
        try: source = resolve(root, entry['path'])
        except (ValueError, OSError): raise HTTPException(422, 'invalid_source')
        if not source.name.endswith('.nii.gz'):
            raise HTTPException(422, 'requires_3d_nifti_gz')
        job = uuid.uuid4().hex
        with lock:
            if len(jobs) >= 1000: raise HTTPException(503, 'job_registry_full_restart_required')
            jobs[job] = {'status':'queued'}
            try: queue.put_nowait((job,request,entry,source))
            except Full:
                del jobs[job]
                raise HTTPException(429, 'queue_full')
        return {'job_id':job, 'status':'queued'}

    @app.get('/jobs/{job}')
    def status(job: str, authorization: str = Header(default='')):
        auth(authorization)
        with lock: result = jobs.get(job)
        if result is None: raise HTTPException(404,'unknown_job')
        return result

    @app.get('/jobs/{job}/artifacts/{name}')
    def artifact(job: str, name: str, authorization: str = Header(default='')):
        result = status(job, authorization)
        if result.get('execution_status') != 'completed' or name not in result['artifacts']:
            raise HTTPException(404,'unknown_artifact')
        return FileResponse(output/result['artifact_job']/name)
    return app


def from_env():
    from .runtime import verify
    fingerprint = verify()
    return create_app(os.environ['MRI_INPUT_ROOT'], os.environ['MRI_OUTPUT_ROOT'],
        json.loads(Path(os.environ['MRI_MANIFEST']).read_text()), Path(os.environ['MRI_TOKEN_FILE']).read_text().strip(),
        fingerprint)
