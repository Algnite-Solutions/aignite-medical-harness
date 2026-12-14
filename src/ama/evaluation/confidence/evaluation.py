"""Reserved trajectory-only entry point for confidence."""
from ...trajectory import Trajectory
from ..base import BaseEvaluation
from ..schemas import EvaluationResult


class ConfidenceEvaluation(BaseEvaluation):
    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        raise NotImplementedError("confidence evaluation is not implemented")
