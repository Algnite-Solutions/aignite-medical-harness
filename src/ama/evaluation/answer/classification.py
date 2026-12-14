"""Exact membership and equality after whitespace and case normalization."""
from typing import Any

from ..schemas import EvaluationResult
from .base import BaseEvaluator


def label_key(label: object) -> str:
    return " ".join(label.split()).casefold() if isinstance(label, str) else ""


def validate_labels(labels: list[str], reference: str) -> set[str]:
    vocabulary = {label_key(label) for label in labels}
    if len(vocabulary) < 2 or "" in vocabulary or len(vocabulary) != len(labels):
        raise ValueError("expected distinct nonempty labels after normalization")
    if label_key(reference) not in vocabulary:
        raise ValueError("reference outside classification labels")
    return vocabulary


class ClassificationEvaluator(BaseEvaluator):
    """An incorrect in-vocabulary answer is valid. Missing and unknown answers score zero."""

    name = "classification"

    def evaluate(self, prediction: object, reference: str, **context: Any) -> EvaluationResult:
        labels = validate_labels(context["labels"], reference)
        pred = label_key(prediction)
        return self.result(context, float(pred == label_key(reference)), pred in labels)
