"""Apply a set of independent metrics to the same prediction."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .base import BaseMetric
from .schemas import EvaluationResult


class Evaluator:
    """Each metric contributes one named result, irrespective of ordering."""

    def __init__(self, metrics: Iterable[BaseMetric]):
        self.metrics = tuple(metrics)
        names = {"completion", "valid_answer_rate", "output_quality", "llm_judge_parse_rate"}
        if not self.metrics:
            raise ValueError("expected at least one metric")
        for metric in self.metrics:
            if metric.name in names:
                raise ValueError(f"duplicate metric name: {metric.name!r}")
            names.add(metric.name)

    def evaluate(self, prediction: str, reference: str, **context: Any) -> dict[str, EvaluationResult]:
        return {metric.name: metric.evaluate(prediction, reference, **context) for metric in self.metrics}
