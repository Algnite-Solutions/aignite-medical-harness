"""Grade a submitted diagnosis with its reasoning summary as context."""
import json
from typing import Any

from ..llm_judge import LLMJudge
from ..schemas import EvaluationResult
from .base import BaseEvaluator


class OpenQAEvaluator(BaseEvaluator):
    name = "open_qa"

    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def evaluate(self, prediction: object, reference: str, **context: Any) -> EvaluationResult:
        if not isinstance(prediction, str) or not prediction.strip():
            return self.result(context, 0.0, False)
        candidate = json.dumps({"diagnosis": prediction, "reasoning_summary": context.get("reasoning_summary", "")},
                               ensure_ascii=False)
        try:
            grade = self.judge.judge(candidate, reference, question=context.get("question"))
        except (ValueError, RuntimeError, OSError) as exc:
            # Transport/parser failures are missing measurements, never clinical errors.
            return self.result(context, None, True, judge_error=type(exc).__name__)
        return self.result(context, grade.pop("score"), True, **grade)
