"""Build a per-decision inventory from visible catalogs and tool results only."""
from __future__ import annotations

import json
import re

from .evidence import EvidenceView

_CATALOGS = {"reports": "report_id", "images": "image_id", "tests": "test_id", "examinations": "exam_id"}


def _object(text: str) -> dict:
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _name(row: dict) -> str | None:
    for key in ("exam_name", "name", "label"):
        if isinstance(row.get(key), str) and row[key].strip():
            return row[key].strip()
    modalities = row.get("modalities")
    if isinstance(modalities, list):
        return ", ".join(str(x) for x in modalities) or None
    return " ".join(str(row[k]) for k in ("modality", "region") if row.get(k)) or None


def _exam(exam_id: str) -> dict:
    return {
        "exam_id": exam_id, "name": None, "state": "unknown",
        "listed_in": [], "requests": [], "results": [], "fact_ids": [],
    }


def exam_inventory(view: EvidenceView) -> dict[str, dict]:
    """Keep listing, request and delivery distinct. An error is not a negative finding."""
    exams = {}
    for msg in view.evidence:
        if msg["source"] == "observation":
            continue
        body = msg["text"].partition("\nCiteable evidence IDs: ")[0].strip()
        obj = _object(body)
        location = {"ref": msg["id"], "message_index": msg["message_index"],
                    "call_turn": msg.get("call_turn"), "tool": msg["source"]}
        if msg["source"].startswith("list_"):
            for group, field in _CATALOGS.items():
                entries = obj.get(group)
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, dict) or not isinstance(entry.get(field), str):
                        continue
                    key = entry[field]
                    exam = exams.setdefault(key, _exam(key))
                    exam["name"] = _name(entry) or exam["name"]
                    exam["listed_in"].append(location)
                    if exam["state"] == "unknown":
                        exam["state"] = "available_not_received"
            continue

        arguments = msg.get("arguments")
        args = arguments if isinstance(arguments, dict) else _object(arguments or "")
        requested = [args[k] for k in _CATALOGS.values() if isinstance(args.get(k), str)]
        released = msg.get("evidence_ids", [])
        results = obj.get("results")
        labs = {r["evidence_id"]: r for r in results
                if isinstance(r, dict) and isinstance(r.get("evidence_id"), str)} if isinstance(results, list) else {}
        keys = list(dict.fromkeys([*released, *requested, *labs]))
        if not keys:
            # A tool can return a report without releasing a citeable ID.
            keys = [msg["id"]]
        failed = (bool(obj.get("error")) or obj.get("status") in ("error", "failed")
                  or body.casefold().startswith(("error:", "tool error:", "tool call failed")))
        empty = results == [] or body.lower().startswith("no microbiology results available")
        for key in keys:
            exam = exams.setdefault(key, _exam(key))
            exam["requests"].append(location)
            if failed:
                continue
            data = labs.get(key, obj)
            exam["name"] = _name(data) or exam["name"]
            if not exam["name"] and msg["source"] in ("get_test", "get_examination") and ":\n" in body:
                exam["name"] = body.split(":\n", 1)[0]
            if not exam["name"] and msg["source"] not in ("imaging", "get_test", "get_examination", "request_image"):
                exam["name"] = msg["source"].replace("_", " ")
            if empty:
                if not exam["results"]:
                    exam["state"] = "not_available"
            elif (body or msg.get("image_count")) and (not released or key in released or key in labs):
                exam["results"].append(location)
                exam["state"] = "received"
    return exams


def link_facts(exams: dict[str, dict], units: list[dict], answer: str) -> None:
    """Link specific IDs only. A panel reference does not identify every analyte."""
    for unit in units:
        for fact in unit["facts"]:
            fact["exam_states"] = {}
            for key in fact["exam_ids"]:
                exam = exams.get(key)
                fact["exam_states"][key] = exam["state"] if exam else "unknown"
                if exam:
                    exam["fact_ids"].append(fact["fact_id"])
            # No specific exam ID leaves acquisition unknown, even for an S verdict.
            fact["acquisition_states"] = sorted(set(fact["exam_states"].values())) or ["unknown"]
    for key, exam in exams.items():
        names = [key, exam["name"]]
        literal = any(re.search(r"(?<!\w)" + re.escape(n) + r"(?!\w)", answer, re.I)
                      for n in names if n and len(n) > 1)
        # Absence of a match is not proof that the model ignored this exam.
        exam["mention"] = "literal" if literal else "judge_link" if exam["fact_ids"] else "not_detected"
