"""Token-level F1 evaluator for normalized text answers."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .base import BaseEvaluator
from .schemas import EvaluationResult


class TokenF1Evaluator(BaseEvaluator):
    """Evaluate token-level F1 using multiset overlap on normalized strings.

    Formula: 2 * |pred & ref| / (|pred| + |ref|) over whitespace tokens.
    Output range is [0.0, 1.0]. Blank predictions are invalid and score 0.0;
    empty references also score 0.0. Normalization is the caller's responsibility.
    """

    name = "token_f1"

    def evaluate(
        self,
        prediction: str,
        reference: str,
        **context: Any,
    ) -> EvaluationResult:
        """Compute multiset token F1 and return a unified EvaluationResult."""
        valid = bool(prediction.strip())
        score = token_f1(prediction, reference)
        return EvaluationResult(
            score=score,
            valid_answer=valid,
            metrics={self.name: score},
        )


def token_f1(prediction: str, reference: str) -> float:
    """Token overlap for already normalized answers, including repeated words."""
    pred, gold = Counter(prediction.split()), Counter(reference.split())
    if not pred or not gold:
        return 0.0
    overlap = sum((pred & gold).values())
    return 2 * overlap / (sum(pred.values()) + sum(gold.values()))