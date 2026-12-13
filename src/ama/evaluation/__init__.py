"""Shared metrics, evaluator and report types."""
from .base import BaseMetric
from .evaluator import Evaluator
from .metrics.classification import Classification, normalize_answer
from .metrics.keyword_match import KeywordMatch, normalize_open_answer
from .metrics.llm_judge import LLMJudge, MEDVAL_RISK_SCORES
from .schemas import EpisodeEvaluation, EvaluationReport, EvaluationResult, RateMetric, TurnEvaluation

score_open_qa = Evaluator([KeywordMatch()], name="open_qa", binary_metric=Classification())

__all__ = [
    "BaseMetric", "Classification", "EpisodeEvaluation", "EvaluationReport", "EvaluationResult",
    "Evaluator", "KeywordMatch", "LLMJudge", "MEDVAL_RISK_SCORES", "RateMetric", "TurnEvaluation",
    "normalize_answer", "normalize_open_answer", "score_open_qa",
]
