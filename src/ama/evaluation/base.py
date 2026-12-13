"""A dimension evaluates a single recorded episode."""
from abc import ABC, abstractmethod

from ..trajectory import Trajectory
from .schemas import EvaluationResult, RateMetric


def rate(num: int | float, den: int) -> dict:
    return RateMetric(num=num, den=den).model_dump()


class BaseEvaluation(ABC):
    @abstractmethod
    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        """Return the results for this episode without modifying its trace."""

    def summarize(self, group: list[EvaluationResult]) -> dict:
        """Summarize one evaluator across episodes, excluding missing measurements."""
        scores = [r.score for r in group if r.score is not None]
        return {"expected": len(group), "coverage": rate(len(scores), len(group)),
                "score": rate(sum(scores), len(scores))}
