"""Comparison of a single prediction and its reference, adapted from AMA PR #49."""
from abc import ABC, abstractmethod
from typing import Any

from ..schemas import EvaluationResult


class BaseEvaluator(ABC):
    """Evaluate one prediction against one reference."""

    name: str

    @abstractmethod
    def evaluate(self, prediction: object, reference: str, **context: Any) -> EvaluationResult:
        """Return a score and distinguish invalid answers from valid mistakes."""

    def result(self, context: dict, score: float | None, valid: bool, **metadata: Any) -> EvaluationResult:
        return EvaluationResult(
            episode_id=context["episode_id"], observation_id=context["observation_id"],
            turn_index=context.get("turn_index"), dimension="answer", evaluator=self.name,
            score=score, metrics={"valid_answer": valid}, metadata=metadata,
        )
