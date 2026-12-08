"""Single-label top-1 classification scorer against eval.json rules.labels."""
from __future__ import annotations

from .turns import iter_turns, validate_labels

SCORER = "classification_top1"


def score_classification(dataset, decisions, *, histories=None):
    """Match a single label per episode against eval.json rules.labels."""
    from ..scorer import _rate

    def key(label):
        return " ".join(label.split()).casefold() if isinstance(label, str) else None

    rules = dataset.eval_config.rules if dataset.eval_config else {}
    labels = validate_labels(rules.get("labels"))
    vocabulary = {key(label): label for label in labels}
    if len(vocabulary) != len(labels):
        raise ValueError("duplicate classification labels after normalization")
    if any(len(ep.turns) != 1 for ep in dataset.episodes):
        raise ValueError("classification expects one turn per episode")
    per = {}
    for eid, row, target, answer in iter_turns(dataset, decisions):
        gold = target.get("answer")
        if not isinstance(gold, dict) or key(gold.get("label")) not in vocabulary:
            raise ValueError(f"invalid label target: {eid}/{row['turn_id']}")
        label = answer["label"] if isinstance(answer, dict) and set(answer) == {"label"} else answer
        label_key = key(label)
        is_object = isinstance(answer, dict) and bool(label_key)
        pred = vocabulary.get(label_key) if row["termination"] == "completed" else None
        per[eid] = {
            "turn_id": row["turn_id"],
            "submitted": row["decision"] is not None,
            "predicted_label": pred,
            "correct": pred == vocabulary[key(gold["label"])],
            "valid_choice": pred is not None,
            "answer_is_object": is_object,
            "termination": row["termination"],
        }
    fields = {
        "accuracy": "correct",
        "valid_choice": "valid_choice",
        "completion": "submitted",
        "answer_object_format": "answer_is_object",
    }
    aggregate = {name: _rate(sum(row[field] for row in per.values()), len(per)) for name, field in fields.items()}
    return {"scorer": SCORER, "per_episode": per, "aggregate": aggregate}
