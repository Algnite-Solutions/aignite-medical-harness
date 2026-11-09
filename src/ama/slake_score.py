"""Simple lexical SLAKE scores; CLOSED does not imply yes/no."""
from __future__ import annotations

from .pathvqa_score import normalize_answer, _f1


def score_slake(dataset, decisions, *, histories=None):
    """Score final answers only; histories is accepted for the shared evaluator."""
    from .scorer import expected_rows

    per_episode, groups, submitted, valid = {}, {k: [] for k in ("OPEN", "CLOSED")}, 0, 0
    for ep in dataset.episodes:
        target = dataset.targets.get(ep.id)
        entries = []
        for row in expected_rows(ep, decisions):
            gold = target.turns.get(row["turn_id"], {}) if target else {}
            reference, kind = normalize_answer(gold.get("answer")), gold.get("answer_type")
            if not reference or kind not in groups:
                raise ValueError(f"missing or invalid SLAKE target: {ep.id}")
            decision = row.get("decision")
            answer = normalize_answer(decision.get("answer") if isinstance(decision, dict) else None)
            exact = int(bool(answer) and answer == reference)
            entry = {"turn_id": row["turn_id"], "answer_type": kind, "valid_answer": bool(answer),
                "exact_match": exact, "termination": row.get("termination")}
            if kind == "OPEN":
                entry["token_f1"] = _f1(answer, reference)
            groups[kind].append(entry)
            entries.append(entry)
            submitted += decision is not None
            valid += bool(answer)
        per_episode[ep.id] = {"turns": entries}
    n = sum(len(v) for v in groups.values())
    aggregate = {"n_expected": n, "completion_rate": submitted / n if n else None,
        "valid_answer_rate": valid / n if n else None,
        "exact_match": sum(e["exact_match"] for v in groups.values() for e in v) / n if n else None}
    for kind, entries in groups.items():
        name = kind.lower()
        aggregate[f"{name}_count"] = len(entries)
        aggregate[f"{name}_exact_match"] = sum(e["exact_match"] for e in entries) / len(entries) if entries else None
    aggregate["open_token_f1"] = sum(e["token_f1"] for e in groups["OPEN"]) / len(groups["OPEN"]) if groups["OPEN"] else None
    return {"scorer": "slake_v1", "per_episode": per_episode, "aggregate": aggregate}
