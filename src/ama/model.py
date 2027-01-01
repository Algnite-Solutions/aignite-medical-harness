"""模型接入：配置别名 → 原样消息 → API；图像只在发送时编码。"""
from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import math
import os
import ssl
import urllib.error
import urllib.request
from pathlib import Path

# Restrict explicit keyless chat to the two verified internal services.
_DGX_BASE_URLS = {"http://10.214.105.106:8000/v1", "http://10.214.105.106:18146/v1"}
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/gif"}


class ModelError(RuntimeError):
    def __init__(self, message: str, *, http_status: int | None = None,
                 rate_limit_headers: dict[str, str] | None = None,
                 retryable: bool = False, transport_error: str | None = None):
        super().__init__(message)
        self.http_status = http_status
        self.rate_limit_headers = rate_limit_headers or {}
        self.retryable = retryable
        self.transport_error = transport_error


def http_model_error(message, exc):
    """Classify a single failed request; transports never retry themselves."""
    allowed = {"retry-after", "ratelimit-limit", "ratelimit-remaining", "ratelimit-reset",
               "x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset",
               "x-ratelimit-limit-requests", "x-ratelimit-remaining-requests",
               "x-ratelimit-reset-requests", "x-ratelimit-limit-tokens",
               "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens"}
    headers = {name.lower(): value[:256] for name, value in exc.headers.items()
               if name.lower() in allowed and isinstance(value, str)} if exc.headers else {}
    retryable = exc.code in {408, 409, 429} or 500 <= exc.code < 600
    if exc.code == 429:
        # Inspect only a bounded error object, never log its body (may contain secrets).
        permanent = {'insufficient_quota', 'billing_hard_limit_reached',
                     'organization_spend_limit_exceeded', 'project_spend_limit_exceeded',
                     'organization_usage_limit_exceeded'}
        try:
            error = json.loads(exc.read(8192)).get('error', {})
            if isinstance(error, dict) and any(error.get(k) in permanent for k in ('code', 'type')
                                                if isinstance(error.get(k), str)):
                retryable = False
        except (ValueError, TypeError, AttributeError, OSError, http.client.HTTPException):
            pass
    return ModelError(message, http_status=exc.code, rate_limit_headers=headers, retryable=retryable)


def connection_model_error(prefix, exc):
    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    return ModelError(prefix + type(exc).__name__,
                      retryable=not isinstance(reason, ssl.SSLCertVerificationError),
                      transport_error=type(exc).__name__)


def image(path: str | Path) -> dict:
    """历史中保留可读的路径，不放 base64。"""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"image not found: {path}")
    if mimetypes.guess_type(path.name)[0] not in IMAGE_TYPES:
        raise ValueError(f"unsupported image type: {path.name}")
    return {"type": "image", "path": str(path)}


def content(value: str | list) -> str | list[dict]:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        raise ValueError("message must be text or a list of text/image parts")
    parts = []
    for part in value:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
        elif isinstance(part, dict) and part.get("type") == "image":
            parts.append(image(part["path"]))
        elif isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            parts.append(dict(part))
        else:
            raise ValueError("unsupported message part")
    return parts


def wire_messages(history: list[dict]) -> list[dict]:
    """只编码图像；不改变消息顺序、角色或工具调用关系。"""
    result = []
    for message in history:
        wire = dict(message)
        if isinstance(message.get("content"), list):
            parts = []
            for part in message["content"]:
                if part["type"] == "image":
                    path = Path(part["path"])
                    data = path.read_bytes()
                    # Upstream files can have a misleading extension. Declare the
                    # byte format while preserving every image byte and its order.
                    mime = mimetypes.guess_type(path.name)[0]
                    if data.startswith(b"\x89PNG\r\n\x1a\n"):
                        mime = "image/png"
                    elif data.startswith(b"\xff\xd8\xff"):
                        mime = "image/jpeg"
                    elif data[:6] in (b"GIF87a", b"GIF89a"):
                        mime = "image/gif"
                    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
                        mime = "image/webp"
                    encoded = base64.b64encode(data).decode("ascii")
                    parts.append({"type": "image_url", "image_url": {
                        "url": f"data:{mime};base64,{encoded}"}})
                else:
                    parts.append(dict(part))
            wire["content"] = parts
        result.append(wire)
    return result


class Model:
    def __init__(self, name: str, config: dict, timeout: float = 60):
        allowed = {"base_url", "model", "api_key_env", "auth", "temperature", "max_tokens",
                   "chat_template_kwargs", "tool_call_parser",
                   "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty",
                   "max_completion_tokens", "reasoning_effort", "store"}
        if set(config) - allowed:
            raise ValueError(f"unsupported model options: {sorted(set(config) - allowed)}")
        if "max_completion_tokens" in config:
            limit = config["max_completion_tokens"]
            if type(limit) is not int or limit <= 0 or "max_tokens" in config:
                raise ValueError("max_completion_tokens must be positive and cannot accompany max_tokens")
        if "store" in config and type(config["store"]) is not bool:
            raise ValueError("invalid model option: store")
        for key, lower, upper, lower_open in (
                ("top_p", 0, 1, True), ("min_p", 0, 1, False),
                ("presence_penalty", -2, 2, False),
                ("repetition_penalty", 0, None, True)):
            if key not in config:
                continue
            value = config[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < lower
                    or (lower_open and value == lower)
                    or (upper is not None and value > upper)):
                raise ValueError(f"invalid model option: {key}")
        if "top_k" in config:
            value = config["top_k"]
            if isinstance(value, bool) or not isinstance(value, int) or (value != -1 and value < 1):
                raise ValueError("invalid model option: top_k")
        if config.get("tool_call_parser") not in (None, "antangel"):
            raise ValueError("unsupported tool_call_parser")
        for key in ("base_url", "model"):
            if not config.get(key):
                raise ValueError(f"missing model option: {key}")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.name, self.config, self.timeout = name, dict(config), timeout
        self.last_usage = None
        self.last_response_metadata = None
        if "auth" in config:
            if (config["auth"] != "none" or config["base_url"].rstrip("/") not in _DGX_BASE_URLS
                    or "api_key_env" in config):
                raise ValueError("auth=none requires the internal DGX endpoint and no api_key_env")
            self._key = None
        else:
            if not config.get("api_key_env"):
                raise ValueError("missing model option: api_key_env")
            self._key = os.environ.get(config["api_key_env"])
            if not self._key:
                raise ValueError(f"missing API key environment variable: {config['api_key_env']}")

    @classmethod
    def from_config(cls, name: str, config_path: str | Path = "ama.json", timeout: float = 60):
        models = json.loads(Path(config_path).read_text(encoding="utf-8"))["models"]
        if name not in models:
            raise ValueError(f"unknown model alias: {name}")
        if models[name].get('api') == 'responses':
            from .responses_model import ResponsesModel
            return ResponsesModel(name, models[name], timeout)
        return cls(name, models[name], timeout)

    def _before_request(self):
        """Scheduling hook after payload preparation, immediately before sending."""

    def _on_http_error(self, status):
        """Allow bounded schedulers to stop peers before episode cleanup."""

    def complete(self, history: list[dict], tools: list[dict] | None = None, *,
                 response_format: dict | None = None) -> dict:
        self.last_usage = None
        self.last_response_metadata = None
        payload = {"model": self.config["model"], "messages": wire_messages(history),
                   "temperature": self.config.get("temperature", 0)}
        for key in ("max_tokens", "chat_template_kwargs", "top_p", "top_k", "min_p",
                    "presence_penalty", "repetition_penalty", "max_completion_tokens", "reasoning_effort", "store"):
            if key in self.config:
                payload[key] = self.config[key]
        if response_format is not None:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools
            if self.config.get("tool_call_parser") == "antangel":
                payload["tool_choice"] = "none"
        headers = {"Content-Type": "application/json"}
        if self._key:
            headers["Authorization"] = f"Bearer {self._key}"
        request = urllib.request.Request(
            self.config["base_url"].rstrip("/") + "/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST")
        self._before_request()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            self._on_http_error(exc.code)
            hint = ""
            if exc.code in {400, 415, 422} and any(m["role"] == "tool" for m in history) and any(
                    isinstance(m.get("content"), list) and any(
                        isinstance(part, dict) and part.get("type") == "image"
                        for part in m["content"]) for m in history):
                hint = "; request contains tools and images; check service support (history was not rewritten)"
            raise http_model_error(f"model endpoint returned HTTP {exc.code}{hint}", exc) from None
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
            self.last_response_metadata = {'transport_error': type(exc).__name__, 'usage_unknown': True}
            raise connection_model_error('model connection failed: ', exc) from None
        except (ValueError, UnicodeError):
            raise ModelError("model endpoint returned invalid JSON") from None
        try:
            self.last_usage = data.get("usage")
            choice = data["choices"][0]
            message = choice["message"]
            reasoning = message.get('reasoning_content')
            if not isinstance(reasoning, str) or not reasoning:
                reasoning = message.get('reasoning')
            self.last_response_metadata = {
                'finish_reason': choice.get('finish_reason') if choice.get('finish_reason') in
                    {'stop', 'length', 'tool_calls', 'content_filter', 'function_call'} else 'other',
                'text_content_present': isinstance(message.get('content'), str) and bool(message['content']),
                'reasoning_characters': len(reasoning) if isinstance(reasoning, str) else 0,
                'tool_call_count': len(message.get('tool_calls') or []),
            }
            if (isinstance(data.get('model'), str) and 0 < len(data['model']) <= 256
                    and all(c.isalnum() or c in '._:/-' for c in data['model'])):
                self.last_response_metadata['model'] = data['model']
            if not isinstance(message, dict):
                raise ValueError()
            if tools and self.config.get("tool_call_parser") == "antangel":
                from .antangel import parse_tool_calls
                try:
                    message = parse_tool_calls(message, tools)
                except ValueError as exc:
                    raise ModelError(f"invalid AntAngel tool call: {exc}") from None
            return message
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise ModelError("model response has no assistant message") from None
