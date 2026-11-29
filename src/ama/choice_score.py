"""Exact single-choice scoring shared by datasets with different label formats."""

from collections import Counter


SCORER = "closed_qa_choice_v1"


def choice_reference(target):
    """Read the reference shape used by the shared scorer."""
    options = target.get("options")
    answer = target.get("answer")
    gold = answer.get("choice") if isinstance(answer, dict) else None
    if (
        not isinstance(options, list)
        or len(options) < 2
        or any(not isinstance(label, str) or not label.strip() for label in options)
        or len(set(options)) != len(options)
        or gold not in options
    ):
        raise ValueError("invalid choice reference")
    return gold, options


def evaluate_choices(
    dataset, decisions, reference, *, task="choice", single_turn=False,
    allow_choice_object=True, require_completed=True, reject_extra_predictions=True,
):
    """Match expected turns once and collect facts for canonical and legacy reports."""
    from .scorer import _rate, expected_rows

    if reject_extra_predictions and set(decisions) - {ep.id for ep in dataset.episodes}:
        raise ValueError(f"unknown {task} prediction episode")
    per_episode = {}
    counts = Counter()
    terminations = Counter()
    total = 0

    for episode in dataset.episodes:
        if single_turn and len(episode.turns) != 1:
            raise ValueError(f"expected a single {task} turn: {episode.id}")
        submitted = decisions.get(episode.id, [])
        turn_ids = {turn.id for turn in episode.turns}
        # MedFrameQA v1 ignores unknown turns and scores duplicates as missing.
        known = [row for row in submitted
                 if isinstance(row.get("turn_id"), str) and row["turn_id"] in turn_ids]
        occurrences = Counter(row["turn_id"] for row in known)
        if reject_extra_predictions and (len(known) != len(submitted) or any(
            count > 1 for count in occurrences.values()
        )):
            raise ValueError(f"duplicate or unknown prediction turn: {episode.id}")
        unique = [row for row in known if occurrences[row["turn_id"]] == 1]

        target = dataset.targets.get(episode.id)
        turns = []
        for row in expected_rows(episode, {episode.id: unique}):
            turn_id = row["turn_id"]
            try:
                gold, options = reference(target.turns.get(turn_id, {}) if target else {})
            except (ValueError, KeyError, TypeError):
                raise ValueError(f"invalid {task} reference: {episode.id}/{turn_id}") from None

            decision = row["decision"]
            answer = decision.get("answer") if isinstance(decision, dict) else None
            choice_object = allow_choice_object and isinstance(answer, dict) and set(answer) == {"choice"}
            choice = answer["choice"] if choice_object else answer
            termination = row["termination"]
            valid = (
                (not require_completed or termination == "completed")
                and isinstance(choice, str)
                and choice in options
            )
            strict = (row.get("output_validation") or {}).get("strict_compliance") is True
            entry = {
                "turn_id": turn_id,
                "correct": valid and choice == gold,
                "valid_answer": valid,
                "strict_output_compliance": strict,
                "ama_format": valid and choice_object and strict,
                "execution_failed": termination not in {"completed", "invalid_decision"},
                "termination": termination,
            }
            turns.append(entry)
            counts.update(key for key, value in entry.items() if value is True)
            terminations[termination] += 1
            total += 1
        per_episode[episode.id] = turns

    aggregate = {
        "accuracy": _rate(counts["correct"], total),
        "valid_answer_rate": _rate(counts["valid_answer"], total),
        "ama_format_rate": _rate(counts["ama_format"], total),
        "strict_output_compliance": _rate(counts["strict_output_compliance"], total),
        "execution_failure_count": counts["execution_failed"],
        "termination_counts": dict(sorted(terminations.items())),
    }
    return per_episode, aggregate


def single_turn_report(scorer, per_episode, aggregate, *, include_execution):
    """Preserve the flat per-episode shape of older single-turn datasets."""
    fields = ("correct", "valid_answer", "ama_format", "termination")
    totals = ("accuracy", "valid_answer_rate", "ama_format_rate")
    if include_execution:
        fields += ("execution_failed",)
        totals += ("execution_failure_count", "termination_counts")
    return {
        "scorer": scorer,
        "per_episode": {eid: {field: turns[0][field] for field in fields} for eid, turns in per_episode.items()},
        "aggregate": {key: aggregate[key] for key in totals},
    }


def score_closed_qa_choice(dataset, decisions, *, histories=None):
    per_episode, aggregate = evaluate_choices(dataset, decisions, choice_reference)
    # AMA's CLI supplies protocol-wide output quality separately.
    del aggregate["strict_output_compliance"]
    return {
        "scorer": SCORER,
        "per_episode": {eid: {"turns": turns} for eid, turns in per_episode.items()},
        "aggregate": aggregate,
    }
