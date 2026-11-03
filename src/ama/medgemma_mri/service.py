import hmac
import json
import os
import threading
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from .schema import ReadRequest
from .engine import Engine, TransformersBackend


def create_app(engine, key):
    if len(key) < 24:
        raise ValueError('API key must contain at least 24 characters')
    app = FastAPI(docs_url=None, redoc_url=None)
    lock = threading.Lock()

    @app.middleware('http')
    async def guard(request, call_next):
        from starlette.responses import JSONResponse
        if not hmac.compare_digest(request.headers.get('x-api-key', ''), key):
            return JSONResponse({'error':'unauthorized'}, status_code=401)
        size = 0
        chunks = []
        async for chunk in request.stream():
            size += len(chunk)
            if size > 8192:
                return JSONResponse({'error':'request_too_large'}, status_code=413)
            chunks.append(chunk)
        request._body = b''.join(chunks)
        return await call_next(request)

    @app.post('/read')
    def read(request: ReadRequest):
        if not lock.acquire(blocking=False):
            raise HTTPException(429, 'busy')
        try:
            return engine.read(request)
        except ValueError:
            raise HTTPException(422, 'invalid_input_or_output') from None
        except Exception:
            raise HTTPException(503, 'inference_failed') from None
        finally:
            lock.release()
    return app


def app_factory():
    backend = TransformersBackend(os.environ['MRI_MODEL_DIR'], os.environ['MRI_MODEL_REVISION'])
    engine = Engine(os.environ['MRI_DATA_ROOT'], json.loads(Path(os.environ['MRI_MANIFEST']).read_text()), backend)
    return create_app(engine, Path(os.environ['MRI_KEY_FILE']).read_text().strip())
