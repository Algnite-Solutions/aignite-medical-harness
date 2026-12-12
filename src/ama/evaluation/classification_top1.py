"""Single-label top-1 accuracy over all expected episodes.

Each episode has one turn. A completed answer may be a label string or an
object containing only `label`. Collapse whitespace and case-fold the prediction,
reference and configured labels, then require an exact vocabulary match.
Accuracy is the number of correct labels divided by all episodes. A wrong
in-vocabulary label is valid but scores zero. Missing, failed, malformed and
unknown predictions are invalid and also score zero.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..data import Dataset
from .base import BaseScorer, Decisions
from .closed_qa_choice import ChoiceEvaluator
from .schemas import EpisodeEvaluation, RateMetric, ScorerReport, TurnEvaluation
from .turns import iter_turns, validate_labels

SCORER = "classification_top1"


def _key(label: object) -> str:
    return " ".join(label.split()).casefold() if isinstance(label, str) else ""


class ClassificationScorer(BaseScorer):
    """Resolve labels to their canonical spelling before scoring a single choice."""

    name = SCORER
    primary_metric = "accuracy"

    def answer_text(self, answer: object) -> str:
        """Accept a plain label or an object containing only the label."""
        if isinstance(answer, dict) and set(answer) == {"label"}:
            answer = answer["label"]
        return super().answer_text(answer)

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Score one label per episode using the vocabulary in eval.json."""
        rules = dataset.eval_config.rules if dataset.eval_config else {}
        labels = validate_labels(rules.get("labels"))
        vocabulary = {_key(label): label for label in labels}
        if len(vocabulary) != len(labels):
            raise ValueError("duplicate classification labels after normalization")
        if any(len(ep.turns) != 1 for ep in dataset.episodes):
            raise ValueError("classification expects one turn per episode")

        evaluator = ChoiceEvaluator()
        per = {}
        objects = 0
        for eid, row, target, answer in iter_turns(dataset, decisions):
            gold = target.get("answer")
            if not isinstance(gold, dict) or _key(gold.get("label")) not in vocabulary:
                raise ValueError(f"invalid label target: {eid}/{row['turn_id']}")
            reference = vocabulary[_key(gold["label"])]
            key = _key(self.answer_text(answer))
            is_object = isinstance(answer, dict) and bool(key)
            objects += is_object
            pred = vocabulary.get(key) if row["termination"] == "completed" else None
            result = evaluator.evaluate(pred or "", reference, options=labels)
            turn = TurnEvaluation.from_row(
                row, self.primary_metric, {evaluator.name: result},
                predicted_label=pred, reference_label=reference, answer_is_object=is_object,
            )
            per[eid] = EpisodeEvaluation(turns=[turn])
        return self._report(per, {"answer_object_format": RateMetric(num=objects, den=len(per))})


score_classification = ClassificationScorer()
