"""Exact-match evaluator for normalized text answers."""
from __future__ import annotations

from typing import Any

from .base import BaseEvaluator
from .schemas import EvaluationResult


class ExactMatchEvaluator(BaseEvaluator):
    """Evaluate exact match between normalized strings.

    Return 1.0 for a non-blank exact match and 0.0 otherwise.
    Blank predictions are invalid. Normalization is the caller's responsibility.
    """

    name = "exact_match"

    def evaluate(
        self,
        prediction: str,
        reference: str,
        **context: Any,
    ) -> EvaluationResult:
        """Compare normalized prediction against reference."""
        score, valid = _match(prediction, reference)
        return EvaluationResult(
            score=score,
            valid_answer=valid,
            metrics={self.name: score},
        )


def _match(prediction: str, reference: str) -> tuple[int, bool]:
    valid = bool(prediction.strip())
    return int(valid and prediction == reference), valid


def exact_match(prediction: str, reference: str) -> int:
    """Compare normalized text. Two empty strings do not count as a hit."""
    return _match(prediction, reference)[0]
