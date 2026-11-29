"""Compatibility entry point for MedFrameQA exact-label scoring."""

import string

from .choice_score import evaluate_choices


def _reference(target):
    labels = target.get("labels")
    gold = target.get("answer")
    if (not isinstance(labels, list) or not 2 <= len(labels) <= 26
            or labels != list(string.ascii_uppercase[:len(labels)]) or gold not in labels):
        raise ValueError("invalid MedFrameQA labels")
    return gold, labels


def score_medframeqa(dataset, decisions, *, histories=None):
    per_episode, aggregate = evaluate_choices(
        dataset, decisions, _reference, task="MedFrameQA", allow_choice_object=False,
        require_completed=False, reject_extra_predictions=False,
    )
    fields = ("turn_id", "correct", "valid_answer", "strict_output_compliance")
    return {
        "scorer": "medframeqa_v1",
        "per_episode": {eid: {"turns": [{key: row[key] for key in fields} for row in turns]}
                        for eid, turns in per_episode.items()},
        "aggregate": {
            "answer_accuracy": aggregate["accuracy"],
            "valid_answer_rate": aggregate["valid_answer_rate"],
            "strict_output_compliance": aggregate["strict_output_compliance"],
        },
    }
