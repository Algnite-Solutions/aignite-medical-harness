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


def label_key(label: object) -> str:
    """Compare labels case-insensitively after collapsing whitespace."""
    return " ".join(label.split()).casefold() if isinstance(label, str) else ""


class ClassificationScorer(BaseScorer):
    """Resolve labels to their canonical spelling before scoring a single choice."""

    name = SCORER
    primary_metric = "accuracy"
    answer_field = "label"

    def answer_text(self, answer: object) -> str:
        """Accept a plain label or an object containing only the label."""
        if isinstance(answer, dict) and set(answer) == {self.answer_field}:
            answer = answer[self.answer_field]
        return super().answer_text(answer)

    def _vocabulary(self, dataset: Dataset) -> Mapping[str, str]:
        rules = dataset.eval_config.rules if dataset.eval_config else {}
        labels = validate_labels(rules.get("labels"))
        vocabulary = {label_key(label): label for label in labels}
        if len(vocabulary) != len(labels):
            raise ValueError("duplicate classification labels after normalization")
        return vocabulary

    def _prediction(self, answer: object, termination: str) -> tuple[str, bool]:
        key = label_key(self.answer_text(answer))
        return (key if termination == "completed" else ""), isinstance(answer, dict) and bool(key)

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Score each expected episode against the task vocabulary, including missing answers."""
        vocabulary = self._vocabulary(dataset)
        if any(len(ep.turns) != 1 for ep in dataset.episodes):
            raise ValueError("classification expects one turn per episode")

        evaluator = ChoiceEvaluator()
        per = {}
        objects = 0
        for eid, row, target, answer in iter_turns(dataset, decisions):
            gold = target.get("answer")
            reference = vocabulary.get(label_key(gold.get(self.answer_field))) if isinstance(gold, dict) else None
            if reference is None:
                raise ValueError(f"invalid {self.answer_field} target: {eid}/{row['turn_id']}")
            key, is_object = self._prediction(answer, row["termination"])
            objects += is_object
            pred = vocabulary.get(key)
            result = evaluator.evaluate(pred or "", reference, options=vocabulary.values())
            turn = TurnEvaluation.from_row(
                row, self.primary_metric, {self.primary_metric: result},
                predicted_label=pred, reference_label=reference, answer_is_object=is_object,
            )
            per[eid] = EpisodeEvaluation(turns=[turn])
        return self._report(per, {"answer_object_format": RateMetric(num=objects, den=len(per))})


score_classification = ClassificationScorer()
