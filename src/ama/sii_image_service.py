"""Serve single-image Qwen descriptions and their frozen SII quality scores."""

from __future__ import annotations

import argparse
import base64
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
import time
from uuid import uuid4

from .image_catalog import safe_image_metadata
from .image_service import SII_VERSION, DESCRIPTION_QUALITY_TARGET, image_mime_type
from .model import Model, ModelError, content, image

HEAD_SHA256 = "63ac758dbd03c042042edc389b1fb8a605fc0d0b7217e6dece55f5ae71a30da5"
PROMPT_VERSION = "medthink-single-image-description-v1"
DESCRIPTION_SYSTEM = ("Describe the visible medical image in English. State the anatomy, modality, "
    "and important visible findings, including relevant normal or negative findings. Distinguish "
    "observations from uncertain interpretations. Do not invent clinical history or findings that "
    "cannot be established from this image. Return a concise image description, not a multiple-choice answer.")
SII_QUESTION = "Infer how certain the original model appears to be about its intended answer from its chain of thought."
GENERATION = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5,
    "repetition_penalty": 1.0, "max_tokens": 32768, "chat_template_kwargs": {"enable_thinking": True},
}
MAX_IMAGE_BYTES = 24 * 1024 * 1024
MAX_REQUEST_BYTES = 4 * ((MAX_IMAGE_BYTES + 2) // 3) + 8192
LOGGER = logging.getLogger(__name__)


def sii_prompt(tokenizer, reasoning):
    """Reproduce the release's score-mode prompt for its five answer options."""
    labels = "ABCDE"
    if any(len(tokenizer.encode(label, add_special_tokens=False)) != 1 for label in labels):
        raise ValueError("The SII tokenizer must provide the five original single-token option labels")
    options = "\n".join(f"({label}) {i}: {i / 4:.2f}" for i, label in enumerate(labels))
    state = f"State:\n{reasoning}\nQuestion: {SII_QUESTION}\nOptions:\n{options}"
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": state}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    return prefix + "The correct answer is ("


class SIIConfidenceScorer:
    def __init__(self, model_path, head_path, device):
        from safetensors.torch import load
        import torch
        from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

        weights = Path(head_path).read_bytes()
        if sha256(weights).hexdigest() != HEAD_SHA256:
            raise ValueError(f"Prediction head does not match {SII_VERSION}")
        self.torch = torch
        self.device = torch.device(device)
        self.head = torch.nn.Sequential(
            torch.nn.LayerNorm(5120), torch.nn.Linear(5120, 128), torch.nn.GELU(),
            torch.nn.Dropout(0.3), torch.nn.Linear(128, 1),
        )
        self.head.load_state_dict(load(weights))
        self.head.eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, device_map={"": self.device}, dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True, output_loading_info=True,
        )
        if loading.get("missing_keys") or loading.get("mismatched_keys"):
            raise ValueError("SII encoder checkpoint is incomplete or incompatible")
        self.encoder = model.eval().requires_grad_(False).model.language_model
        self.lock = BoundedSemaphore(1)

    def __call__(self, reasoning):
        ids = self.tokenizer.encode(sii_prompt(self.tokenizer, reasoning), add_special_tokens=False)
        if not 0 < len(ids) <= 65536:
            raise ValueError("SII input exceeds the supported full-CoT token limit")
        torch = self.torch
        with self.lock, torch.inference_mode():
            tokens = torch.tensor([ids], device=self.device)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                hidden = self.encoder(
                    input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False, return_dict=True,
                ).last_hidden_state[0]
            features = torch.cat((hidden[-1].float(), hidden.float().mean(dim=0))).cpu()
            return torch.sigmoid(self.head(features)).item()


def separate_description(reply):
    description = reply.get("content")
    if isinstance(description, list):
        description = "\n".join(part["text"] for part in description if isinstance(part, dict)
                                and part.get("type") == "text" and isinstance(part.get("text"), str))
    description = description if isinstance(description, str) else ""
    tagged = re.fullmatch(r"\s*<think>(.*?)</think>\s*(.*)", description, re.DOTALL)
    if tagged:
        tagged_reasoning, description = tagged.groups()
    elif "<think>" in description or "</think>" in description:
        raise ValueError("Caption model returned an incomplete reasoning block")
    else:
        tagged_reasoning = None
    reasoning = next((value for value in
                      (reply.get("reasoning_content"), reply.get("reasoning"), tagged_reasoning)
                      if isinstance(value, str) and value.strip()), None)
    if not description.strip() or reply.get("tool_calls"):
        raise ValueError("Caption model did not return a plain image description")
    return description.strip(), reasoning


class SIIImageService:
    def __init__(self, caption_model, scorer):
        self.caption_model = caption_model
        self.scorer = scorer

    def analyze(self, payload):
        from PIL import Image

        if not isinstance(payload, dict):
            raise ValueError("Expected an object")
        image_id = payload.get("image_id")
        encoded = payload.get("image_base64")
        if not isinstance(image_id, str) or not 1 <= len(image_id.strip()) <= 256:
            raise ValueError("Expected a single image ID")
        if not isinstance(encoded, str):
            raise ValueError("Expected base64 image data")
        raw = base64.b64decode(encoded, validate=True)
        if not 0 < len(raw) <= MAX_IMAGE_BYTES:
            raise ValueError("Expected one image of at most 24 MiB")
        mime = image_mime_type(raw)
        if payload.get("mime_type") != mime:
            raise ValueError("Image bytes do not match the declared MIME type")
        with Image.open(BytesIO(raw)) as picture:
            if picture.width * picture.height > 40_000_000:
                raise ValueError("Image exceeds 40 million pixels")
            picture.verify()

        labels = safe_image_metadata(payload.get("image_metadata"))
        text = "Describe this single image.\nModality: " + labels["modality"]
        if labels["sub_modality"] != "unknown":
            text += "\nSub-modality: " + labels["sub_modality"]
        started = time.monotonic()
        model = self.caption_model()
        with TemporaryDirectory(prefix="ama-sii-image-") as folder:
            path = Path(folder) / ("image.png" if mime == "image/png" else "image.jpg")
            path.write_bytes(raw)
            reply = model.complete([
                {"role": "system", "content": DESCRIPTION_SYSTEM},
                {"role": "user", "content": content([text, image(path)])},
            ])
        if model.last_finish_reason != "stop":
            raise ModelError("Caption model did not finish its description")
        try:
            description, reasoning = separate_description(reply)
        except ValueError as exc:
            raise ModelError(str(exc)) from exc
        score = self.scorer(reasoning) if reasoning is not None else None
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise RuntimeError("SII returned an invalid quality score")
        details = {"version": SII_VERSION, "target": DESCRIPTION_QUALITY_TARGET,
                   "scope": "general_single_image", "confidence": score,
                   "modality": labels["modality"], "status": "available" if score is not None else "unavailable"}
        if reasoning is None:
            details["reason"] = "missing_actual_reasoning"
        return {
            "request_id": uuid4().hex, "service_version": SII_VERSION, "prompt_version": PROMPT_VERSION,
            "model": model.config["model"], "image_ids": [image_id], "image_sha256": sha256(raw).hexdigest(),
            "answer": description, "analysis": description, "confidence": score, "confidence_details": details,
            "duration_ms": round(1000 * (time.monotonic() - started)), "usage": model.last_usage,
            "trace": {"reasoning_content": reasoning, "finish_reason": "stop", "content": description},
        }


def create_server(service, host="127.0.0.1", port=18210):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, obj):
            data = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ready", "version": SII_VERSION})
            else:
                self.send_json(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/v1/analyze-image":
                return self.send_json(404, {"error": "Unknown route"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    return self.send_json(413, {"error": "Missing or oversized image request", "retryable": False})
                payload = json.loads(self.rfile.read(length))
                result = service.analyze(payload)
            except ModelError as exc:
                return self.send_json(502, {"error": str(exc), "retryable": False})
            except (ValueError, OSError) as exc:
                return self.send_json(400, {"error": str(exc), "retryable": False})
            except Exception:
                LOGGER.exception("Image description or SII inference failed")
                return self.send_json(502, {"error": "SII inference failed", "retryable": False})
            self.send_json(200, result)

    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ama.json"))
    parser.add_argument("--caption-model", default="qwen35-b")
    parser.add_argument("--sii-model", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--device", default="cpu", help="SII inference device, e.g. cpu or cuda:0")
    parser.add_argument("--port", type=int, default=18210)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())["models"][args.caption_model]
    if config.get("model") != "Qwen3.5-9B":
        parser.error("the pinned caption protocol requires Qwen3.5-9B")
    config = {**{key: config[key] for key in ("model", "base_url", "api_key_env")}, **GENERATION}

    def caption_model():
        return Model(args.caption_model, config, timeout=600)

    caption_model()  # Validate model configuration before loading the SII encoder.
    scorer = SIIConfidenceScorer(args.sii_model, args.head, args.device)
    with create_server(SIIImageService(caption_model, scorer), port=args.port) as server:
        print(f"{SII_VERSION} listening on 127.0.0.1:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
