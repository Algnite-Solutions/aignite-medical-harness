"""Reserved trajectory-only entry point for grounding."""
from ...trajectory import Trajectory
from ..base import BaseEvaluation
from ..schemas import EvaluationResult


class GroundingEvaluation(BaseEvaluation):
    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        raise NotImplementedError("grounding evaluation is not implemented")
