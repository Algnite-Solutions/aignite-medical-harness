"""Capture model input at the adapter boundary without storing request headers."""

from contextvars import ContextVar
from hashlib import sha256
import json


request_capture = ContextVar("ama_evidence_request", default=None)


def _sanitize(value):
    if isinstance(value, list):
        return [_sanitize(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "reasoning":
        raw = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
        return {"type": "reasoning", "sha256": sha256(raw).hexdigest()}
    return {
        key: _sanitize(item)
        for key, item in value.items()
        if key not in {"reasoning_content", "encrypted_content", "_responses_output"}
        and not (key == "reasoning" and isinstance(item, str))
    }


def observe_request(protocol, payload):
    capture = request_capture.get()
    if capture is not None:
        capture[:] = [protocol, _sanitize(payload)]


def logical_request(history, tools):
    """Test doubles and custom adapters can report their logical input separately."""
    return _sanitize({"messages": history, "tools": tools})
