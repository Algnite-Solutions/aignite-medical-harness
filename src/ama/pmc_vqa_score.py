"""Score single-choice PMC-VQA Decisions against the entire expected cohort."""
from __future__ import annotations

from collections import Counter

from .data import Dataset

SCORER = "pmc_vqa_choice_v1"
LABELS = ("A", "B", "C", "D")


def score_pmc_vqa(dataset: Dataset, decisions: dict, *, histories=None) -> dict:
    from .scorer import _rate, expected_rows

    if set(decisions) - {episode.id for episode in dataset.episodes}:
        raise ValueError("unknown PMC-VQA prediction episode")
    per_episode = {}
    terminations = Counter()
    correct = valid = compliant = failures = 0
    for episode in dataset.episodes:
        if len(episode.turns) != 1:
            raise ValueError(f"expected a single PMC-VQA turn: {episode.id}")
        turn_id = episode.turns[0].id
        submitted = decisions.get(episode.id, [])
        if len(submitted) > 1 or any(row.get("turn_id") != turn_id for row in submitted):
            raise ValueError(f"duplicate or unknown prediction turn: {episode.id}")
        target = dataset.targets[episode.id].turns[turn_id]
        gold = target["answer"]["choice"]
        if gold not in LABELS or target["options"] != list(LABELS):
            raise ValueError(f"invalid PMC-VQA target: {episode.id}")
        row = expected_rows(episode, decisions)[0]
        termination = row["termination"]
        terminations[termination] += 1
        decision = row["decision"] or {}
        answer = decision.get("answer")
        choice_object = isinstance(answer, dict) and set(answer) == {"choice"}
        choice = answer["choice"] if choice_object else answer
        legal = termination == "completed" and isinstance(choice, str) and choice in LABELS
        hit = legal and choice == gold
        strict = legal and choice_object and (row.get("output_validation") or {}).get("strict_compliance") is True
        # invalid_decision is a returned, unparseable answer, not an execution failure.
        failed = termination not in {"completed", "invalid_decision"}
        correct += hit
        valid += legal
        compliant += strict
        failures += failed
        per_episode[episode.id] = {"correct": hit, "valid_answer": legal, "ama_format": strict,
                                   "execution_failed": failed, "termination": termination}
    count = len(dataset.episodes)
    return {"scorer": SCORER, "per_episode": per_episode, "aggregate": {
        "accuracy": _rate(correct, count), "valid_answer_rate": _rate(valid, count),
        "ama_format_rate": _rate(compliant, count), "execution_failure_count": failures,
        "termination_counts": dict(sorted(terminations.items())),
    }}
