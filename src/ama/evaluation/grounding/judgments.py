"""Validate the judge's per-sentence facts and bind only delivered source IDs."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from ..llm_judge import GROUNDING_SCORES
from .evidence import EvidenceView, released_exam_ids

CLAIM_TYPES = ("factual", "inferential")
VERDICTS = tuple(GROUNDING_SCORES)
_LABELS = {"S": "supported", "U": "unsupported", "C": "contradicted", "image_only": "image_only"}


def grounding_format(units: list[dict], view: EvidenceView) -> dict:
    """Constrain syntax and coverage. Never supply a preferred verdict."""
    def record(**fields):
        return {"type": "object", "properties": fields, "required": list(fields),
                "additionalProperties": False}

    def refs(ids: list[str]) -> dict:
        if not ids:
            return {"const": []}
        return {"type": "array", "items": {"type": "string", "enum": ids}}

    text = {"type": "string", "minLength": 1}
    labels = ["S", "U", "C"]
    if any(m.get("image_count") for m in view.evidence):
        labels.append("image_only")
    fact = record(claim=text, claim_type={"type": "string", "enum": list(CLAIM_TYPES)},
                  evidence_refs=refs([m["id"] for m in view.evidence]),
                  reason=text, exam_ids=refs(released_exam_ids(view.evidence)),
                  verdict={"type": "string", "enum": labels})
    entries = []
    populated = {"type": "array", "items": fact, "minItems": 1}
    empty = {"const": []}
    reasoning_ids = []
    for unit in units:
        index = {"type": "integer", "const": unit["id"]}
        if unit["kind"] == "answer":
            # Compare meanings before the decoder commits to a status.
            choices = []
            if reasoning_ids:
                links = {"type": "array", "minItems": 1,
                         "items": {"type": "integer", "enum": reasoning_ids.copy()}}
                choices.append(record(id=index, comparison=text, answer_status={"const": "duplicate"},
                                      duplicate_of=links, facts=empty))
            choices.extend([
                record(id=index, comparison=text, answer_status={"const": "novel"}, facts=populated),
                record(id=index, comparison=text, answer_status={"const": "non_medical"}, facts=empty),
            ])
        else:
            reasoning_ids.append(unit["id"])
            choices = [record(id=index, facts=populated),
                       record(id=index, facts=empty, skip_reason={"const": "non_medical"})]
        entries.append({"anyOf": choices})
    schema = record(units={"type": "array", "prefixItems": entries, "items": False,
                           "minItems": len(entries), "maxItems": len(entries)})
    return {"type": "json_schema", "json_schema": {
        "name": "received_facts", "strict": True, "schema": schema,
    }}


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError("expected an array of identifiers")
    return list(dict.fromkeys(x.strip() for x in value if x.strip()))


def _text(obj: dict, key: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value.strip()


def _parse_fact(item: dict, sources: dict[str, set[str]], has_image: bool) -> dict:
    if not isinstance(item, dict):
        raise ValueError("invalid fact")
    claim_type = _text(item, "claim_type")
    if claim_type not in CLAIM_TYPES:
        raise ValueError("invalid claim_type")
    label = _text(item, "verdict")
    verdict = _LABELS.get(label, label.lower())
    if verdict not in VERDICTS and not (has_image and verdict == "image_only"):
        raise ValueError("invalid fact verdict")
    refs, unresolved = [], []
    for ref in _strings(item.get("evidence_refs")):
        matches = sources.get(ref, set())
        if len(matches) == 1:
            refs.extend(matches)
        else:
            unresolved.append(ref)
    return {
        "claim": _text(item, "claim"), "claim_type": claim_type,
        "verdict": verdict,
        "reason": _text(item, "reason"),
        "evidence_refs": list(dict.fromkeys(refs)),
        "unresolved_refs": unresolved,
        "missing_evidence_ref": verdict in ("supported", "contradicted") and not refs,
        "exam_ids": _strings(item.get("exam_ids")),
    }


def parse_grounding_units(raw: str, expected_units: list[dict], evidence_items: list[dict]) -> list[dict]:
    """Keep atomic claims, deriving the sentence verdict only after validation."""
    text = re.sub(r"^<think>.*?</think>", "", raw.strip(), count=1, flags=re.S).strip()
    if text.startswith(("```json\n", "```\n")) and text.endswith("```"):
        text = text.split("\n", 1)[1][:-3]
    obj = json.loads(text)
    units = obj.get("units") if isinstance(obj, dict) else None
    if not isinstance(units, list) or len(units) != len(expected_units):
        raise ValueError("incomplete sentence coverage")

    sources = defaultdict(set)
    for message in evidence_items:
        for ref in (message["id"], *message.get("evidence_ids", [])):
            sources[ref].add(message["id"])
    exams = set(released_exam_ids(evidence_items))
    has_image = any(m.get("image_count") for m in evidence_items)
    parsed = []
    for original, entry in zip(expected_units, units, strict=True):
        if (not isinstance(entry, dict) or type(entry.get("id")) is not int
                or original["id"] != entry["id"] or not isinstance(entry.get("facts"), list)):
            raise ValueError("missing, duplicated or out-of-order sentence")
        status = entry.get("answer_status")
        if original["kind"] == "answer":
            allowed = ("novel",) if entry["facts"] else ("duplicate", "non_medical")
            if status not in allowed:
                raise ValueError("invalid answer_status")
            original = {**original, "answer_status": status, "comparison": _text(entry, "comparison")}
        elif "answer_status" in entry or "comparison" in entry:
            raise ValueError("unexpected answer metadata")
        elif not entry["facts"] and entry.get("skip_reason") != "non_medical":
            raise ValueError("only non-medical reasoning may be skipped")

        if status == "duplicate":
            links = entry.get("duplicate_of")
            assessed = {u["id"] for u in parsed if u["kind"] == "reasoning" and u["facts"]}
            if not isinstance(links, list) or not links or any(
                type(link) is not int or link not in assessed for link in links
            ):
                raise ValueError("duplicate_of must reference assessed reasoning")
            original = {**original, "duplicate_of": links}
        elif "duplicate_of" in entry:
            raise ValueError("unexpected duplicate_of")
        facts = []
        for number, item in enumerate(entry["facts"], 1):
            fact = _parse_fact(item, sources, has_image)
            ids = fact["exam_ids"]
            fact["exam_ids"] = [key for key in ids if key in exams]
            fact["unresolved_exam_ids"] = [key for key in ids if key not in exams]
            facts.append({"fact_id": f"{original['id']}.{number}", **fact})
        labels = {f["verdict"] for f in facts}
        priority = ("contradicted", "unsupported", "supported")
        verdict = next((v for v in priority if v in labels), "not_applicable")
        skip = None
        if not facts:
            skip = original["comparison"] if original["kind"] == "answer" else entry["skip_reason"]
        parsed.append({
            **original, "facts": facts, "skip_reason": skip,
            "needs_evidence": verdict in VERDICTS, "verdict": verdict,
            "evidence_refs": list(dict.fromkeys(r for f in facts for r in f["evidence_refs"])),
            "reason": skip or " ".join(f["reason"] for f in facts),
        })
    return parsed
