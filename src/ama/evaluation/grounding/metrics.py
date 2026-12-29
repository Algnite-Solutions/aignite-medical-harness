"""Pool valid factual targets and track excluded outcomes separately."""

from collections import Counter

from ..schemas import EvaluationResult


def trajectory_score(decisions: list[EvaluationResult]) -> float | None:
    """A failed decision invalidates the episode. Legitimate skips add no facts."""
    if any(row.incomplete for row in decisions):
        return None
    n = sum(row.metrics["scored_facts"] for row in decisions)
    if not n:
        return None
    return sum(row.metrics["supported_facts"] for row in decisions) / n


def decision_metrics(targets, skipped):
    counts = Counter("invalid" if t["issue"] else t["gated_support"] or "I" for t in targets)
    n = counts["S"] + counts["C"] + counts["U"]
    metrics = {
        "proposed": len(targets) + len(skipped),
        "located": len(targets),
        "deferred": counts["I"],
        "invalid": counts["invalid"],
        "scored_facts": n,
        "supported_facts": counts["S"],
        "contradicted_facts": counts["C"],
        "unsupported_facts": counts["U"],
    }
    return metrics


def summarize_targets(rows):
    totals = Counter()
    for row in rows:
        totals.update(row.metrics)
    n = totals["scored_facts"]
    return dict(
        decisions=len(rows),
        incomplete=sum(r.incomplete for r in rows),
        valid_target_precision=totals["supported_facts"] / n if n else None,
        **totals,
    )
