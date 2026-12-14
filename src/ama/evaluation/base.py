"""A dimension evaluates a single recorded episode."""
from abc import ABC, abstractmethod
from pathlib import Path

from ..trajectory import Trajectory
from .schemas import DimensionConfig, EvaluationResult, RateMetric


def rate(num: int | float, den: int) -> dict:
    return RateMetric(num=num, den=den).model_dump()


class BaseEvaluation(ABC):
    def __init__(self, config: DimensionConfig | None = None):
        self.config = config

    @classmethod
    def from_run(cls, manifest: dict, config: DimensionConfig, model_config: Path, timeout: float,
                 *, judge_model=None):
        """Dimensions opt in to resources. Reserved entries need only their own configuration."""
        return cls(config=config)

    def snapshot(self) -> dict:
        return {}

    def report_extras(self, trajectories: list[Trajectory], manifest: dict) -> dict:
        return {}

    @abstractmethod
    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        """Return the results for this episode without modifying its trace."""

    def summarize(self, group: list[EvaluationResult]) -> dict:
        """Summarize one evaluator across episodes, excluding missing measurements."""
        scores = [r.score for r in group if r.score is not None]
        return {"expected": len(group), "coverage": rate(len(scores), len(group)),
                "score": rate(sum(scores), len(scores))}
