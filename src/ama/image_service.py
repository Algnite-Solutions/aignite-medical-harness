"""HTTP-only client for server-side visual analysis and confidence experts."""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit
import uuid


def image_mime_type(raw):
    """Use original file bytes; dataset extensions need not match the encoding."""
    if raw.startswith(b'\x89PNG\r\n\x1a\n'):
        return 'image/png'
    if raw.startswith(b'\xff\xd8\xff'):
        return 'image/jpeg'
    raise ValueError('Only original PNG/JPEG image bytes are supported')


def configured_service(config_path=None):
    value = os.environ.get('AMA_IMAGE_SERVICE_URL')
    if value is not None:
        return None if value.strip().lower() in {'', 'direct', 'off'} else value.rstrip('/')
    path = Path(config_path or os.environ.get('AMA_VISION_CONFIG', 'ama.json'))
    try:
        return json.loads(path.read_text()).get('image_analysis_service', {}).get('base_url')
    except (OSError, ValueError, AttributeError):
        return None


class CaseContextImageClient:
    """Bind only the public original question and controlled modality metadata."""
    def __init__(self, delegate, clinical_context, metadata):
        self.delegate = delegate
        self.base_url = delegate.base_url
        self.clinical_context = clinical_context
        self.metadata = metadata

    def analyze(self, query, image_id, path, *, expert_domain=None):
        from .image_catalog import safe_image_metadata
        return self.delegate.analyze(query, image_id, path, expert_domain=expert_domain,
            clinical_context=self.clinical_context,
            image_metadata=safe_image_metadata(self.metadata.get(image_id, {})))


class CaseImageMetadataClient:
    """Supply only non-diagnostic image type labels to the caption-quality tools."""
    def __init__(self, delegate, metadata):
        self.delegate, self.base_url, self.metadata = delegate, delegate.base_url, metadata

    def analyze(self, query, image_id, path, *, expert_domain=None):
        from .image_catalog import safe_image_metadata
        return self.delegate.analyze(query, image_id, path, expert_domain=expert_domain,
            image_metadata=safe_image_metadata(self.metadata.get(image_id, {})))


class ImageServiceClient:
    def __init__(self, base_url, timeout=900):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or parsed.path not in {'', '/'}):
            raise ValueError('Image service requires an HTTP(S) origin')
        self.base_url, self.timeout = base_url.rstrip('/'), timeout

    def analyze(self, query, image_id, path, *, expert_domain=None, clinical_context=None, image_metadata=None, context_images=None):
        if expert_domain is not None and expert_domain not in {
                'ct','mri','ultrasound','xray','pathology','nuclear_medicine','clinical_photo','endoscopy','postprocessing'}:
            raise ValueError('Unknown domain expert')
        path = Path(path)
        primary_raw=path.read_bytes()
        payload = dict(query=query, image_id=image_id, mime_type=image_mime_type(primary_raw),
                       image_base64=base64.b64encode(primary_raw).decode('ascii'))
        if clinical_context is not None:
            payload['clinical_context'] = clinical_context
        if image_metadata is not None:
            payload['image_metadata'] = image_metadata
        expected_context={}
        if context_images is not None:
            if not isinstance(context_images,list) or len(context_images)>48:
                raise ValueError('At most48 original context images are supported')
            encoded=[];total=len(primary_raw)
            for row in context_images:
                key=row['image_id']
                if not isinstance(key,str) or key==image_id or key in expected_context:
                    raise ValueError('Context image IDs must be unique')
                metadata=row.get('image_metadata',{})
                if not isinstance(metadata,dict) or set(metadata)-{'modality','sub_modality'}:
                    raise ValueError('Only modality/sub_modality can accompany context images')
                source=Path(row['file']);raw=source.read_bytes();total+=len(raw)
                if total>24*1024*1024:raise ValueError('Combined original images exceed24MiB')
                expected_context[key]=hashlib.sha256(raw).hexdigest()
                encoded.append({'image_id':key,'image_base64':base64.b64encode(raw).decode('ascii'),
                    'mime_type':image_mime_type(raw),'image_metadata':metadata})
            payload['context_images']=encoded
        key = uuid.uuid4().hex
        # The same ID prevents a lost response from re-generating an answer.
        for attempt in range(3):
            endpoint = '/v1/experts/'+expert_domain+'/analyze-image' if expert_domain else '/v1/analyze-image'
            request = urllib.request.Request(self.base_url+endpoint,
                data=json.dumps(payload).encode(), headers={'Content-Type':'application/json',
                                                           'Idempotency-Key':key})
            try:
                # These are explicit service calls; never send localhost through the tool proxy.
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=self.timeout) as response:
                    result = json.load(response)
                break
            except urllib.error.HTTPError as exc:
                try: details = json.loads(exc.read(8192))
                except (ValueError,OSError): details = {}
                retryable = exc.code in {408,429,502,503,504} and details.get('retryable', True)
                if attempt == 2 or not retryable:
                    raise ValueError(f'Image service HTTP {exc.code}: {details.get("error", "request failed")}') from None
            except (urllib.error.URLError,TimeoutError,OSError) as exc:
                if attempt == 2:
                    raise ValueError('Image service connection failed: '+type(exc).__name__) from None
            except (ValueError,UnicodeError):
                raise ValueError('Image service returned invalid JSON') from None
            time.sleep(2**attempt)
        if not isinstance(result,dict) or any(not isinstance(result.get(k),str) or not result[k].strip()
                                              for k in ('answer','analysis')):
            raise ValueError('Image service omitted answer or analysis')
        if result.get('image_ids') != [image_id]:
            raise ValueError('Image service returned a different evidence ID')
        if context_images is not None:
            primary_sha=hashlib.sha256(primary_raw).hexdigest()
            fingerprint=hashlib.sha256(json.dumps(sorted([primary_sha,*expected_context.values()]),separators=(',',':')).encode()).hexdigest()
            if (result.get('image_sha256')!=primary_sha or result.get('context_image_ids')!=list(expected_context)
                    or result.get('context_image_sha256')!=expected_context or result.get('image_context_sha256')!=fingerprint):
                raise ValueError('Image service returned a different original context set')
        score = result.get('confidence')
        if score is not None and (type(score) not in {float,int} or not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError('Image service returned invalid confidence')
        if not isinstance(result.get('confidence_details'),dict):
            raise ValueError('Image service omitted confidence provenance')
        if not isinstance(result.get('trace'),dict):
            raise ValueError('Image service omitted trace metadata')
        if not isinstance(result.get('model'),str) or not result['model']:
            raise ValueError('Image service omitted model identity')
        if result['confidence_details'].get('confidence') != score:
            raise ValueError('Image service returned conflicting confidence fields')
        if expert_domain and (result['confidence_details'].get('modality') != expert_domain
                              or result['confidence_details'].get('routing_source') != 'agent_selected_expert'):
            raise ValueError('Image service returned a different domain expert')
        trace = result['trace']
        if trace.get('finish_reason') != 'stop':
            raise ValueError('Image service returned an incomplete visual answer')
        if trace.get('reasoning_content') is not None and not isinstance(trace['reasoning_content'],str):
            raise ValueError('Image service returned invalid reasoning metadata')
        return result
