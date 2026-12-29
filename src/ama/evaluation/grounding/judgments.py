"""Extract exact reasoning spans and verify each against a single cited row."""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Kind = Literal["factual", "inferential"]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Focus(Strict):
    focus: str = Field(min_length=1)
    statement_type: Kind


class Component(Strict):
    prefix: str = Field(min_length=1)
    targets: list[Focus]


class Extraction(Strict):
    components: list[Component]


class Verdict(Strict):
    evidence_id: str | None
    statement_type: Kind
    support: Literal["S", "C", "U"] | None


def locate(text, components):
    starts = []
    cursor = 0
    for part in components:
        i = text.find(part.prefix, cursor)
        if not part.prefix.strip() or i < 0 or (not starts and i != 0):
            starts = []
            break
        starts.append(i)
        cursor = i + len(part.prefix)

    seen, targets, skipped = set(), [], []
    for i, part in enumerate(components):
        start = starts[i] if starts else 0
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        for j, item in enumerate(part.targets, 1):
            tid = f"F{i + 1}.{j}"
            focus = item.focus
            for source, left, right in (("block", start, end), ("unique", 0, len(text))):
                if source == "block" and not starts:
                    continue
                pos = text.find(focus, left, right)
                if focus.strip() and pos >= 0 and pos == text.rfind(focus, left, right):
                    if (pos, focus) not in seen:
                        targets.append(
                            {
                                "id": tid,
                                "focus": focus,
                                "early": item.statement_type,
                                "start": pos,
                                "end": pos + len(focus),
                                "source": source,
                            }
                        )
                        seen.add((pos, focus))
                    else:
                        skipped.append(tid)
                    break
            else:
                skipped.append(tid)
    return targets, skipped, starts


def call(model, step, system, user, cls, audit, records=None):
    def obj(**fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    def nullable(values):
        return (
            {"anyOf": [{"type": "string", "enum": list(values)}, {"type": "null"}]}
            if values
            else {"type": "null"}
        )

    kind = {"type": "string", "enum": ["factual", "inferential"]}
    if records is None:
        text = {"type": "string", "minLength": 1}
        item = obj(focus=text, statement_type=kind)
        part = obj(prefix=text, targets={"type": "array", "items": item})
        schema = obj(components={"type": "array", "items": part})
    else:
        schema = obj(evidence_id=nullable(records), statement_type=kind, support=nullable(["S", "C", "U"]))
    fmt = {"type": "json_schema", "json_schema": {"name": step, "strict": True, "schema": schema}}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    audit["request_sha256"] = hashlib.sha256(json.dumps([messages, fmt], sort_keys=True).encode()).hexdigest()
    response = getattr(model, "complete", model)(messages, response_format=fmt)
    raw = response.get("content") if isinstance(response, dict) else response
    return cls.model_validate_json(raw)


def verify(model, prompt, text, target, records, mapping):
    a, b = target["start"], target["end"]
    marked = text[:a] + "<target>" + text[a:b] + "</target>" + text[b:]
    payload = {
        "lab_columns": ["source", "test", "specimen", "category", "reading", "lower", "upper"],
        "records": records,
        "answer": marked,
        "target": target["focus"],
    }
    user = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    v = call(model, "joint", prompt, user, Verdict, target, records)
    eid = v.evidence_id
    issue = ""
    if eid is not None and eid not in mapping:
        issue = "unknown_record"
    elif (v.statement_type == "inferential") != (v.support is None):
        issue = "type_support"
    elif eid is None and v.support in ("S", "C"):
        issue = "missing_evidence"
    defer = "inferential" in (target["early"], v.statement_type)
    target.update(
        **v.model_dump(),
        citation=mapping.get(eid),
        issue=issue,
        defer=defer,
        gated_support=None if defer or issue else v.support,
    )
