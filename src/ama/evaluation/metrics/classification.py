"""Exact single-label classification within an explicit vocabulary."""
from __future__ import annotations

from typing import Any

from ..base import BaseMetric
from ..schemas import EvaluationResult


class Classification(BaseMetric):
    """A wrong label is valid. Blank or unknown labels are invalid and score zero."""

    name = "classification"

    def __init__(self, labels: tuple[str, ...] | None = None):
        self.labels = labels

    def evaluate(self, prediction: str, reference: str, **context: Any) -> EvaluationResult:
        labels = self.labels or context.get("options")
        if not isinstance(labels, (list, tuple)) or len(labels) < 2:
            raise ValueError("classification requires at least two labels")

        def key(label: str) -> str:
            return " ".join(label.split()).casefold() if isinstance(label, str) else ""

        vocabulary = {key(label): label for label in labels}
        if "" in vocabulary or len(vocabulary) != len(labels):
            raise ValueError("expected distinct nonempty labels after normalization")
        if key(reference) not in vocabulary:
            raise ValueError("reference outside classification labels")
        gold = vocabulary[key(reference)]
        pred = vocabulary.get(key(prediction))
        return EvaluationResult(score=float(pred == gold), valid_answer=pred is not None,
                                metadata={"predicted_label": pred, "reference_label": gold})
