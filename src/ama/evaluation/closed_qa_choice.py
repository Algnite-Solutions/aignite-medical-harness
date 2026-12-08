"""Closed-choice QA scorer matching answer.choice to case-sensitive options."""
from __future__ import annotations

from collections import Counter

from .turns import iter_turns, validate_labels

SCORER = "closed_qa_choice"


def match_choice(label, gold, options) -> tuple[bool, bool]:
    valid = isinstance(label, str) and label in options
    return valid, valid and label == gold


def score_closed_qa_choice(dataset, decisions, *, histories=None):
    """Match answer.choice to the case-sensitive options of each question."""
    from ..scorer import _rate

    per = {ep.id: {"turns": []} for ep in dataset.episodes}
    totals, terminations = Counter(), Counter()
    for eid, row, target, answer in iter_turns(dataset, decisions):
        options = validate_labels(target.get("options"))
        gold = target.get("answer")
        if not isinstance(gold, dict) or gold.get("choice") not in options:
            raise ValueError(f"invalid choice reference: {eid}/{row['turn_id']}")
        structured = isinstance(answer, dict) and set(answer) == {"choice"}
        choice = answer["choice"] if structured else answer
        termination = row["termination"]
        valid, correct = match_choice(choice if termination == "completed" else None, gold["choice"], options)
        strict = (row.get("output_validation") or {}).get("strict_compliance") is True
        metrics = {
            "correct": correct,
            "valid_answer": valid,
            "ama_format": valid and structured and strict,
            "execution_failed": termination not in {"completed", "invalid_decision"},
        }
        totals.update(name for name, matched in metrics.items() if matched)
        terminations[termination] += 1
        per[eid]["turns"].append({
            "turn_id": row["turn_id"],
            "termination": termination,
            "strict_output_compliance": strict,
            **metrics,
        })
    n = sum(terminations.values())
    return {
        "scorer": SCORER,
        "per_episode": per,
        "aggregate": {
            "accuracy": _rate(totals["correct"], n),
            "valid_answer_rate": _rate(totals["valid_answer"], n),
            "ama_format_rate": _rate(totals["ama_format"], n),
            "execution_failure_count": totals["execution_failed"],
            "termination_counts": dict(sorted(terminations.items())),
        },
    }
