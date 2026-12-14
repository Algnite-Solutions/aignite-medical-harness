"""Free-text comparison using one selected Judge rubric."""
from typing import Any

from ..schemas import EvaluationResult
from .base import BaseEvaluator
from ..llm_judge import LLMJudge


class OpenQAEvaluator(BaseEvaluator):
    name = "open_qa"

    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def evaluate(self, prediction: object, reference: str, **context: Any) -> EvaluationResult:
        if not isinstance(prediction, str) or not prediction.strip():
            return self.result(context, 0.0, False)
        try:
            grade = self.judge.judge(prediction, reference, question=context.get("question"))
        except (ValueError, RuntimeError, OSError) as exc:
            # Transport/parser failures are missing measurements, never clinical errors.
            return self.result(context, None, True, judge_error=type(exc).__name__)
        return self.result(context, grade.pop("score"), True, **grade)
