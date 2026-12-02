"""Constrained judges: a fixed spec per judgment, a minimal view and a checked answer.

The judge never calls a tool. Code assembles its view from recorded material, the
answer must use the labels of the spec and quote the view verbatim, and an answer
that fails the check is recorded as invalid instead of being repaired or guessed.
A request that fails on the way, as on a dropped connection, is sent again a few times.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from typing import Any

from ..evidence.sources import canonical
from ..model import content, image

# A view never says which run, model or condition produced the material it shows.
FORBIDDEN_KEYS = frozenset({"run_id", "model", "arm", "group", "judge", "score", "termination"})
REQUEST_ATTEMPTS = 4
BACKOFF_SECONDS = (5, 15, 45)


def _failure(exc) -> str:
    """A failed request as its class, HTTP status and transport error; never its body."""
    status, transport = getattr(exc, "http_status", None), getattr(exc, "transport_error", None)
    return (type(exc).__name__ + (f" (HTTP {status})" if status else "")
            + (f" ({transport})" if transport else ""))


@dataclass(frozen=True)
class JudgeSpec:
    id: str
    fields: dict[str, tuple[str, ...]]
    keys: tuple[str, ...]
    prompt: str


class JudgeOutputError(ValueError):
    """The judge answer does not follow its spec."""


def shown_text(view: dict) -> str:
    """What the judge reads: every view item except the attached images, by name."""
    shown = {key: value for key, value in view.items() if key != "images"}
    text = json.dumps(shown, ensure_ascii=False, indent=1)
    if view.get("images"):
        text += "\nImages are attached in this order: " + "; ".join(item["name"] for item in view["images"])
    return text


def parse_answer(spec: JudgeSpec, reply: Any, view: dict) -> dict:
    """The fields of a valid judge answer, or JudgeOutputError."""
    match = re.search(r"\{.*\}", reply if isinstance(reply, str) else json.dumps(reply), re.S)
    try:
        value = json.loads(match.group(0)) if match else None
    except ValueError:
        value = None
    if not isinstance(value, dict):
        raise JudgeOutputError("answer is not a JSON object")
    answer = {}
    for name, labels in spec.fields.items():
        if value.get(name) not in labels:
            raise JudgeOutputError(f"{name} is not one of {list(labels)}")
        answer[name] = value[name]
    quotes = value.get("quotes")
    body = shown_text(view)
    if not isinstance(quotes, list) or not quotes or any(
            not isinstance(quote, str) or not quote.strip() or quote not in body for quote in quotes):
        raise JudgeOutputError("quotes must be exact substrings of the view")
    return {**answer, "quotes": quotes}


def ask(model, spec: JudgeSpec, view: dict) -> dict:
    """One judgment of one view, recorded without any credential."""
    if set(view) != set(spec.keys):
        raise ValueError(f"{spec.id} view needs exactly the keys {list(spec.keys)}")
    if FORBIDDEN_KEYS & set(view):
        raise ValueError(f"{spec.id} view must not name the run or the condition")
    return request_judgment(model, spec.id, spec.prompt, view, lambda text: parse_answer(spec, text, view))


def request_judgment(model, name, prompt, view, parse, *, capture=False):
    """Send a fixed judge view and validate its response with the caller's schema."""
    pictures = [Path(item["path"]) for item in view.get("images", [])]
    body = shown_text(view)
    request = [{"role": "system", "content": prompt},
               {"role": "user", "content": content([body, *(image(path) for path in pictures)])}]
    record: dict[str, Any] = {"spec": name, "valid": False, "error": None, "response_id": None, "usage": None,
                              "request_sha256": sha256(canonical(
                                  [prompt, body, [sha256(path.read_bytes()).hexdigest() for path in pictures]])).hexdigest()}
    if capture:
        record["input"] = body
    for attempt in range(1, REQUEST_ATTEMPTS + 1):
        try:
            reply = model.complete(request)
            break
        except Exception as exc:  # A failed request is an invalid judgment, not a verdict.
            # Only what the model adapter marks retryable is sent again: a dropped connection, a timeout,
            # HTTP 408, 409, 429 or 5xx. An answer the adapter could not read is not.
            if attempt == REQUEST_ATTEMPTS or not getattr(exc, "retryable", False):
                record.update(error=f"request failed: {_failure(exc)}", attempts=attempt)
                return record
            time.sleep(BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)])
    record["attempts"] = attempt
    text = reply.get("content")
    record.update(response_sha256=sha256((text if isinstance(text, str) else json.dumps(text)).encode("utf-8")).hexdigest(),
                  response_id=(getattr(model, "last_response_metadata", None) or {}).get("response_id"),
                  usage=getattr(model, "last_usage", None))
    if capture:
        record["response"] = text
    try:
        record.update(parse(text), valid=True)
    except JudgeOutputError as exc:
        record["error"] = str(exc)
    return record


def double(model, spec: JudgeSpec, view: dict) -> dict:
    """Two independent judgments of one view and whether they agree, field by field."""
    first, second = ask(model, spec, view), ask(model, spec, view)
    valid = first["valid"] and second["valid"]
    return {"first": first, "second": second, "valid": valid,
            "agreement": {name: first[name] == second[name] for name in spec.fields} if valid else
            {name: False for name in spec.fields}}


def combine(spec: JudgeSpec, judged: dict, passing: dict[str, tuple[str, ...]]) -> dict:
    """One resolved label per field.

    An agreed label stands. A disagreement is `disputed` and does not pass. An
    invalid answer is `invalid`. Neither is guessed or sent to a third judge.
    """
    resolved = {}
    for name in spec.fields:
        if not judged["valid"]:
            resolved[name] = {"label": "invalid", "pass": False, "status": "invalid"}
        elif judged["agreement"][name]:
            label = judged["first"][name]
            resolved[name] = {"label": label, "pass": label in passing[name], "status": "agreed"}
        else:
            resolved[name] = {"label": "disputed", "pass": False, "status": "disputed"}
    return resolved


def passes(resolved: dict) -> bool | None:
    """True when every field passes, False when one fails or is disputed, None when invalid."""
    if any(field["status"] == "invalid" for field in resolved.values()):
        return None
    return all(field["pass"] for field in resolved.values())
