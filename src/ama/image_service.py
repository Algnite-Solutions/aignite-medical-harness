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


SII_VERSION = "sii-confidence-v1.0.0"
DESCRIPTION_QUALITY_TARGET = "reference_guided_image_description_quality"
DEFAULT_SII_SERVICE_URL = "http://127.0.0.1:18210"


def sii_service_url(config_path=None):
    env = os.environ.get("AMA_SII_IMAGE_SERVICE_URL")
    if env:
        return env
    path = Path(config_path or os.environ.get("AMA_VISION_CONFIG", "ama.json"))
    try:
        settings = json.loads(path.read_text())
    except FileNotFoundError:
        return DEFAULT_SII_SERVICE_URL
    return settings.get("sii_image_service", {}).get("base_url", DEFAULT_SII_SERVICE_URL)


class ImageServiceClient:
    def __init__(self, base_url, timeout=900):
        parsed = urlsplit(base_url)
        if (parsed.scheme not in {'http', 'https'} or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or parsed.path not in {'', '/'}):
            raise ValueError('Image service requires an HTTP(S) origin')
        self.base_url, self.timeout = base_url.rstrip('/'), timeout

    def analyze(self, query, image_id, path, *, image_metadata=None, require_sii=False):
        raw = Path(path).read_bytes()
        payload = dict(image_id=image_id, mime_type=image_mime_type(raw),
                       image_base64=base64.b64encode(raw).decode("ascii"))
        if not require_sii:
            payload["query"] = query
        if image_metadata is not None:
            payload["image_metadata"] = image_metadata
        key = uuid.uuid4().hex
        # SII live requests can be expensive and cannot be safely replayed after a lost reply.
        attempts = 1 if require_sii else 3
        for attempt in range(attempts):
            request = urllib.request.Request(self.base_url + '/v1/analyze-image',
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
                if attempt == attempts - 1 or not retryable:
                    raise ValueError(f'Image service HTTP {exc.code}: {details.get("error", "request failed")}') from None
            except (urllib.error.URLError,TimeoutError,OSError) as exc:
                if attempt == attempts - 1:
                    raise ValueError('Image service connection failed: '+type(exc).__name__) from None
            except (ValueError,UnicodeError):
                raise ValueError('Image service returned invalid JSON') from None
            time.sleep(2**attempt)
        if not isinstance(result,dict) or any(not isinstance(result.get(k),str) or not result[k].strip()
                                              for k in ('answer','analysis')):
            raise ValueError('Image service omitted answer or analysis')
        if result.get('image_ids') != [image_id]:
            raise ValueError('Image service returned a different evidence ID')
        if result.get("image_sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError("Image service returned a different image SHA-256")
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
        if require_sii:
            details = result["confidence_details"]
            if (result.get("service_version") != SII_VERSION or details.get("version") != SII_VERSION
                    or details.get("target") != DESCRIPTION_QUALITY_TARGET):
                raise ValueError(f"Image service must return {SII_VERSION} description-quality provenance")
            if score is None and not details.get("reason"):
                raise ValueError("Image service omitted the reason the SII score is unavailable")
        trace = result['trace']
        if trace.get('finish_reason') != 'stop':
            raise ValueError('Image service returned an incomplete visual answer')
        if trace.get('reasoning_content') is not None and not isinstance(trace['reasoning_content'],str):
            raise ValueError('Image service returned invalid reasoning metadata')
        return result
