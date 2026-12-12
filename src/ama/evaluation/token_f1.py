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
        pred, gold = Counter(prediction.split()), Counter(reference.split())
        overlap = (pred & gold).total()
        score = 2 * overlap / (pred.total() + gold.total()) if pred and gold else 0.0
        return EvaluationResult(
            score=score,
            valid_answer=bool(pred),
            metrics={self.name: score},
        )
