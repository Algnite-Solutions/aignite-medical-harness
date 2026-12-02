"""Send AMA grounding reviews and validate each evidence locator."""

import json

from ..evidence.sources import canonical
from .grounding_prompts import PROMPTS, VERSION, prompt_digest
from .judge import JudgeOutputError, request_judgment


def _answer(value):
    try:
        answer = json.loads(value)
    except (TypeError, ValueError) as exc:
        raise JudgeOutputError("expected a JSON object") from exc
    if not isinstance(answer, dict):
        raise JudgeOutputError("expected a JSON object")
    return answer


def parse_screening(value):
    obj = _answer(value)
    if set(obj) != {"needs_evidence"} or obj["needs_evidence"] not in ("Yes", "No"):
        raise JudgeOutputError("expected needs_evidence to be Yes or No")
    return obj


def _check_region(region, size):
    return (isinstance(region, list) and len(region) == 4 and all(type(x) is int for x in region)
            and 0 <= region[0] < region[2] <= size[0] and 0 <= region[1] < region[3] <= size[1])


def _check_locator(locator, evidence):
    if not isinstance(locator, dict) or not isinstance(locator.get("evidence_id"), str):
        return False
    locations = evidence.get(locator["evidence_id"], [])
    if locator.get("relation") not in ("supports", "contradicts"):
        return False
    keys = set(locator) - {"evidence_id", "relation"}
    for location in locations:
        if "text" in location and keys == {"quote"}:
            quote = locator["quote"]
            if isinstance(quote, str) and quote.strip() and quote in location["text"]:
                return True
        if location["kind"] == "image" and keys in ({"finding"}, {"finding", "region"}):
            if (isinstance(locator["finding"], str) and locator["finding"].strip()
                    and ("region" not in locator or _check_region(locator["region"], location["size"]))):
                return True
        if "value" in location and keys == {"value"}:
            try:
                if canonical(locator["value"]) == canonical(location["value"]):
                    return True
            except (TypeError, ValueError):
                return False
    return False


def parse_support(value, items):
    obj = _answer(value)
    if (set(obj) != {"support", "contradicts_key_fact", "locations"}
            or obj["support"] not in ("full", "partial", "none", "uncertain")
            or type(obj["contradicts_key_fact"]) is not bool or not isinstance(obj["locations"], list)):
        raise JudgeOutputError("invalid evidence-support response fields")
    evidence = {}
    for item in items:
        evidence.setdefault(item.data["evidence_id"], []).append(item.data)
    if any(not _check_locator(locator, evidence) for locator in obj["locations"]):
        raise JudgeOutputError("location does not match shown evidence")
    relations = {locator["relation"] for locator in obj["locations"]}
    if obj["support"] in {"full", "partial"} and "supports" not in relations:
        raise JudgeOutputError("supported content requires an evidence location")
    if obj["contradicts_key_fact"] and ("contradicts" not in relations or obj["support"] == "full"):
        raise JudgeOutputError("a key contradiction requires a contradictory location and prevents full support")
    return obj


class GroundingJudge:
    def __init__(self, model, *, capture=False):
        self.model = model
        self.capture = capture
        self.requests = 0
        self.invalid_requests = 0

    def screen(self, context):
        return self._ask("needs_evidence", context, parse_screening)

    def support(self, context, evidence, *, candidate=None):
        view = {**context, "evidence": [item.data for item in evidence],
                "images": [{"name": item.data["evidence_id"], "path": item.image}
                           for item in evidence if item.image is not None]}
        step = "support"
        if candidate is not None:
            step = "verify_support"
            view["proposed_judgment"] = candidate
        return self._ask(step, view, lambda value: parse_support(value, evidence))

    def _ask(self, step, view, parse):
        result = request_judgment(self.model, step, PROMPTS[step], view, parse, capture=self.capture)
        self.requests += 1
        self.invalid_requests += int(not result["valid"])
        return {**result, "prompt_version": VERSION, "prompt_sha256": prompt_digest(step)}
