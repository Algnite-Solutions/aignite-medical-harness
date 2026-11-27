"""SLAKE delegated scoring: layered answer match, localization, counting and delegation.

The scorer stays deterministic. A `residual` answer is neither counted correct
nor judged here; it is the input of the constrained answer judge.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from .pathvqa_score import normalize_answer

SCORER = "slake_delegated_v1"
NORMALIZATION = "slake-delegated-v1"
IOU_THRESHOLD = 0.5
MAX_COVERED_TOKENS = 8
LABEL_ALIASES = {"lower jaw": "mandible", "brainstem": "brain stem", "urinary bladder": "bladder"}
DEFAULT_RULES = {"normalization": NORMALIZATION, "iou_threshold": IOU_THRESHOLD,
                 "max_covered_tokens": MAX_COVERED_TOKENS, "aliases": LABEL_ALIASES, "anatomy_terms": []}
TIERS = ("exact", "normalized", "reference_covered", "residual", "mismatch", "invalid")
RULE_CORRECT = ("exact", "normalized", "reference_covered")

_ARTICLES = frozenset({"a", "an", "the", "and", "or"})
_NEGATIONS = frozenset({"no", "not", "without", "none", "absent", "negative"})
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_LOCALIZATION = re.compile(r"^Localization:\s*(\[\[.*\]\])\s*$", re.M)


def _number(word: str) -> str:
    if word in _ONES:
        return str(_ONES.index(word))
    if word in _TENS:
        return str((_TENS.index(word) + 2) * 10)
    return word


def _singular(word: str) -> str:
    """Drop a regular English plural ending; keep words such as `yes` and `class`."""
    if word in {"yes", "its", "is", "us"} or word.endswith(("ss", "us", "is")) or len(word) < 4:
        return word
    for suffix, stem in (("ies", "y"), ("ches", "ch"), ("shes", "sh"), ("xes", "x"),
                         ("ses", "s"), ("zes", "z"), ("s", "")):
        if word.endswith(suffix):
            return word[:-len(suffix)] + stem
    return word


def normalize_tokens(value: Any, aliases: dict[str, str] | None = None) -> list[str]:
    """Comparison tokens: casefolded, singular, digits for number words, no articles."""
    if not isinstance(value, str):
        return []
    words = " " + " ".join(re.findall(r"[a-z0-9]+", value.casefold())) + " "
    for variant in sorted(aliases or {}, key=len, reverse=True):
        words = words.replace(" " + " ".join(variant.casefold().split()) + " ", " " + aliases[variant] + " ")
    tokens, index = [], 0
    words = words.split()
    while index < len(words):
        word = words[index]
        if word in _ARTICLES:
            index += 1
            continue
        if word in _TENS and index + 1 < len(words) and words[index + 1] in _ONES[1:10]:
            tokens.append(str((_TENS.index(word) + 2) * 10 + _ONES.index(words[index + 1])))
            index += 2
            continue
        tokens.append(_singular(_number(word)))
        index += 1
    return tokens


def _covers(reference: list[str], prediction: list[str], rules: dict[str, Any]) -> bool:
    """The prediction keeps every reference word and adds no negation or other organ."""
    if len(prediction) > rules["max_covered_tokens"]:
        return False
    extra = set(prediction) - set(reference)
    return (set(reference) <= set(prediction) and not (_NEGATIONS & (set(prediction) - set(reference)))
            and not (extra & set(rules["anatomy_terms"])))


def answer_tier(reference: Any, prediction: Any, answer_type: str, rules: dict[str, Any] | None = None) -> str:
    """One of TIERS; CLOSED and yes/no references never reach the judge."""
    rules = {**DEFAULT_RULES, **(rules or {})}
    if not isinstance(prediction, str) or not prediction.strip():
        return "invalid"
    if normalize_answer(prediction) == normalize_answer(reference):
        return "exact"
    wanted, given = normalize_tokens(reference, rules["aliases"]), normalize_tokens(prediction, rules["aliases"])
    if sorted(wanted) == sorted(given):
        return "normalized"
    if not wanted or answer_type == "CLOSED" or set(wanted) <= {"yes", "no"}:
        return "mismatch"
    if len(wanted) == len(given) == 1 and wanted[0].isdigit() and given[0].isdigit():
        return "mismatch"
    return "reference_covered" if _covers(wanted, given, rules) else "residual"


def parse_count(value: Any) -> int | None:
    """Integer for a numeral or one English number word, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    tokens = normalize_tokens(value) if isinstance(value, str) else [str(value)]
    return int(tokens[0]) if len(tokens) == 1 and tokens[0].isdigit() else None


def iou(a: list[float], b: list[float]) -> float:
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def parse_boxes(summary: Any, size: list[int]) -> list[list[float]]:
    """Boxes of the single Localization line; any malformed output is an empty list."""
    found = _LOCALIZATION.findall(summary if isinstance(summary, str) else "")
    if len(found) != 1:
        return []
    try:
        value = json.loads(found[0])
    except ValueError:
        return []
    if not isinstance(value, list) or not 0 < len(value) <= 8:
        return []
    valid = all(isinstance(box, list) and len(box) == 4 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in box)
        and 0 <= box[0] < box[2] <= size[0] and 0 <= box[1] < box[3] <= size[1] for box in value)
    return [[float(v) for v in box] for box in value] if valid else []


def localize(summary: Any, alternatives: list[list[float]], size: list[int], threshold: float) -> dict[str, Any]:
    """Extra predicted boxes dilute the score, as in the exploration pilot."""
    predicted = parse_boxes(summary, size)
    best = max((iou(box, ref) for box in predicted for ref in alternatives), default=0.0)
    score = best / len(predicted) if predicted else 0.0
    return {"predicted": predicted, "iou": score, "success": score >= threshold}


def _sealed(content: Any) -> bool:
    try:
        value, _ = json.JSONDecoder().raw_decode(content)
    except (ValueError, TypeError):
        return False
    return isinstance(value, dict) and str(value.get("evidence_id", "")).startswith("research:")


def delegation(history: list[dict] | None, message_range: list[int] | None = None) -> dict[str, Any | None]:
    """Whether the main agent called research_run in this turn and got a sealed job.

    Both are None when no conversation was recorded.
    """
    if history is None:
        return {"attempted": None, "sealed": None}
    messages = history[message_range[0]:message_range[1]] if message_range else history
    calls = {call.get("id") for message in messages if message.get("role") == "assistant"
             for call in message.get("tool_calls") or []
             if (call.get("function") or {}).get("name") == "research_run"}
    results = [message.get("content") for message in messages
               if message.get("role") == "tool" and message.get("tool_call_id") in calls]
    return {"attempted": bool(calls), "sealed": any(_sealed(content) for content in results)}


def _rate(num: int, den: int) -> float | None:
    return num / den if den else None


def score_slake_delegated(dataset, decisions: dict[str, list[dict[str, Any]]], *, histories=None) -> dict[str, Any]:
    from .scorer import expected_rows

    rules = {**DEFAULT_RULES, **(dataset.eval_config.rules if dataset.eval_config else {})}
    per_episode, turns = {}, []
    for ep in dataset.episodes:
        target = dataset.targets.get(ep.id)
        rows = []
        for row in expected_rows(ep, decisions):
            gold = target.turns.get(row["turn_id"], {}) if target else {}
            if gold.get("excluded") or "answer_type" not in gold:
                rows.append({"turn_id": row["turn_id"], "excluded": gold.get("excluded", "missing_target"),
                             "termination": row["termination"]})
                continue
            decision = row.get("decision") or {}
            history = (histories or {}).get(ep.id)
            job = delegation(history, row.get("message_range"))
            tier = answer_tier(gold["answer"], decision.get("answer"), gold["answer_type"], rules)
            correct = tier in RULE_CORRECT and job["sealed"] is True
            entry = {"turn_id": row["turn_id"], "answer_type": gold["answer_type"], "excluded": None,
                     "content_type": gold.get("content_type"), "answer_tier": tier, "delegation": job,
                     "rule_correct": tier in RULE_CORRECT, "correct": correct, "termination": row["termination"]}
            if "counting" in gold:
                prediction = parse_count(decision.get("answer"))
                entry["count"] = {"gold": gold["counting"]["gold"], "prediction": prediction,
                                  "correct": prediction == gold["counting"]["gold"],
                                  "absolute_error": None if prediction is None else abs(prediction - gold["counting"]["gold"])}
            if "localization" in gold and gold["localization"].get("status") in ("auto", "approved"):
                reference = gold["localization"]
                entry["localization"] = localize(decision.get("reasoning_summary"), reference["boxes"],
                                                 reference["image_size"], rules["iou_threshold"])
            rows.append(entry)
            turns.append(entry)
        per_episode[ep.id] = {"turns": rows}

    counted = [t for t in turns if "count" in t]
    parsed = [t["count"] for t in counted if t["count"]["prediction"] is not None]
    located = [t["localization"] for t in turns if "localization" in t]
    tiers = Counter(t["answer_tier"] for t in turns)
    by_type = {}
    for kind in ("OPEN", "CLOSED"):
        group = [t for t in turns if t["answer_type"] == kind]
        by_type[kind.lower()] = {"n": len(group), "rule_correct": sum(t["rule_correct"] for t in group),
                                 "correct": sum(t["correct"] for t in group)}
    content = {}
    for name in sorted({t["content_type"] for t in turns if t["content_type"]}):
        group = [t for t in turns if t["content_type"] == name]
        content[name] = {"n": len(group), "rule_correct": sum(t["rule_correct"] for t in group)}
    jobs = Counter("unknown" if t["delegation"]["sealed"] is None else
                   "sealed" if t["delegation"]["sealed"] else "failed" if t["delegation"]["attempted"] else "missing"
                   for t in turns)
    return {"scorer": SCORER, "per_episode": per_episode, "aggregate": {
        "n_expected": len(turns), "normalization": rules["normalization"],
        "answer_tiers": {tier: tiers.get(tier, 0) for tier in TIERS},
        "rule_correct": _rate(sum(t["rule_correct"] for t in turns), len(turns)),
        "rule_correct_count": sum(t["rule_correct"] for t in turns),
        "answer_correct": _rate(sum(t["correct"] for t in turns), len(turns)),
        "answer_correct_count": sum(t["correct"] for t in turns),
        "delegation": dict(jobs), "by_answer_type": by_type, "by_content_type": content,
        "localization": {"n": len(located), "mIoU": _rate(sum(x["iou"] for x in located), len(located)),
                         "acc_at_0_5": _rate(sum(x["success"] for x in located), len(located))},
        "counting": {"n": len(counted), "accuracy": _rate(sum(c["count"]["correct"] for c in counted), len(counted)),
                     "parse_rate": _rate(len(parsed), len(counted)),
                     "mae": _rate(sum(c["absolute_error"] for c in parsed), len(parsed))},
    }}
