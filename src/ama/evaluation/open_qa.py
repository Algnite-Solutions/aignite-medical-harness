"""Open-ended QA scorer with pluggable Metric[str, str] evaluators and optional LLM judge."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..data import Dataset, Turn
from .base import Metric
from .exact_match import exact_match
from .llm_judge import LLMJudge
from .text import normalize_open_answer
from .token_f1 import token_f1
from .turns import iter_turns

SCORER = "open_qa"

DEFAULT_METRICS: dict[str, Metric[str, str]] = {
    "exact_match": exact_match,
    "token_f1": token_f1,
}


def _first_image_path(folder: Path, turn: Turn) -> Path | None:
    for evidence in turn.evidence:
        if evidence.type == "image" and evidence.file:
            candidate = folder / evidence.file
            if candidate.is_file():
                return candidate
    return None


def score_open_qa(
    dataset: Dataset,
    decisions,
    *,
    histories=None,
    metrics: Mapping[str, Metric[str, str]] | None = None,
    judge: LLMJudge | None = None,
    judge_with_image: bool = False,
):
    """Score text answers and optionally ask an LLM to judge nonmatching answers."""
    from ..scorer import _rate

    active_metrics = DEFAULT_METRICS if metrics is None else dict(metrics)
    turns_by_key = {(ep.id, turn.id): turn for ep in dataset.episodes for turn in ep.turns}
    per = {ep.id: {"turns": []} for ep in dataset.episodes}
    totals = Counter()
    judge_score_total = 0.0
    judge_attempted = 0
    judge_ok = 0

    for eid, row, target, answer in iter_turns(dataset, decisions):
        turn_id = row["turn_id"]
        raw_gold = target.get("answer")
        gold = normalize_open_answer(raw_gold)
        if not gold:
            raise ValueError(f"empty text target: {eid}/{turn_id}")
        raw_pred = answer if (row["termination"] == "completed" and isinstance(answer, str)) else ""
        pred = normalize_open_answer(raw_pred)
        turn_metrics: dict[str, Any] = {name: metric(pred, gold) for name, metric in active_metrics.items()}
        turn_metrics["valid_answer"] = bool(pred)
        totals.update(turn_metrics)

        entry: dict[str, Any] = {"turn_id": turn_id, "termination": row["termination"], **turn_metrics}
        if judge is not None:
            if not pred:
                entry.update(llm_judge=0.0, llm_judge_verdict="empty")
            elif pred == gold:
                entry.update(llm_judge=1.0, llm_judge_verdict="exact_match")
            else:
                turn = turns_by_key[eid, turn_id]
                image_path = _first_image_path(dataset.folder, turn) if judge_with_image else None
                judge_attempted += 1
                try:
                    judged = judge.judge(raw_pred, raw_gold, question=turn.observation, image_path=image_path)
                except (ValueError, RuntimeError, OSError) as exc:
                    entry.update(llm_judge=None, llm_judge_error=f"{type(exc).__name__}: {exc}")
                else:
                    judge_ok += 1
                    entry.update(
                        llm_judge=judged["score"],
                        llm_judge_verdict=judged["verdict"],
                        llm_judge_reason=judged["reason"],
                    )
            judge_score_total += entry["llm_judge"] or 0.0
        per[eid]["turns"].append(entry)

    n = sum(len(ep["turns"]) for ep in per.values())
    aggregate = {name: _rate(totals[name], n) for name in active_metrics}
    aggregate["valid_answer_rate"] = _rate(totals["valid_answer"], n)
    if judge is not None:
        aggregate["llm_judge"] = _rate(judge_score_total, n)
        # Count each turn sent to the judge once, even if it needed a retry.
        aggregate["llm_judge_parse_rate"] = _rate(judge_ok, judge_attempted)
    return {"scorer": SCORER, "per_episode": per, "aggregate": aggregate}
