"""Open-ended QA scorer with pluggable Metric[str, str] evaluators."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping

from .base import Metric
from .exact_match import exact_match
from .text import normalize_open_answer
from .token_f1 import token_f1
from .turns import iter_turns

SCORER = "open_qa"

DEFAULT_METRICS: dict[str, Metric[str, str]] = {
    "exact_match": exact_match,
    "token_f1": token_f1,
}


def score_open_qa(
    dataset,
    decisions,
    *,
    histories=None,
    metrics: Mapping[str, Metric[str, str]] | None = None,
):
    """Score a string answer with pluggable text metrics (default: exact_match, token_f1).

    Custom metrics (including an LLM judge implementing Metric[str, str]) can be passed
    via ``metrics`` without modifying the dataset/turn scoring pipeline.
    """
    from ..scorer import _rate

    active_metrics = DEFAULT_METRICS if metrics is None else dict(metrics)
    per = {ep.id: {"turns": []} for ep in dataset.episodes}
    totals = Counter()
    for eid, row, target, answer in iter_turns(dataset, decisions):
        gold = normalize_open_answer(target.get("answer"))
        if not gold:
            raise ValueError(f"empty text target: {eid}/{row['turn_id']}")
        pred = normalize_open_answer(answer) if row["termination"] == "completed" else ""
        turn_metrics = {name: metric(pred, gold) for name, metric in active_metrics.items()}
        turn_metrics["valid_answer"] = bool(pred)
        totals.update(turn_metrics)
        per[eid]["turns"].append({"turn_id": row["turn_id"], "termination": row["termination"], **turn_metrics})
    n = sum(len(ep["turns"]) for ep in per.values())
    aggregate = {name: _rate(totals[name], n) for name in active_metrics}
    aggregate["valid_answer_rate"] = _rate(totals["valid_answer"], n)
    return {"scorer": SCORER, "per_episode": per, "aggregate": aggregate}
