"""Dataset-independent evaluation metrics and scorers."""
from __future__ import annotations

from .base import Metric, Pred, Ref
from .classification_top1 import SCORER as CLASSIFICATION_TOP1_SCORER, score_classification
from .closed_qa_choice import SCORER as CLOSED_QA_CHOICE_SCORER, match_choice, score_closed_qa_choice
from .exact_match import exact_match
from .llm_judge import LLMJudge, MEDVAL_RISK_SCORES
from .open_qa import DEFAULT_METRICS, SCORER as OPEN_QA_SCORER, score_open_qa
from .text import normalize_answer, normalize_open_answer
from .token_f1 import token_f1

__all__ = [
    "CLASSIFICATION_TOP1_SCORER",
    "CLOSED_QA_CHOICE_SCORER",
    "DEFAULT_METRICS",
    "LLMJudge",
    "MEDVAL_RISK_SCORES",
    "Metric",
    "OPEN_QA_SCORER",
    "Pred",
    "Ref",
    "exact_match",
    "match_choice",
    "normalize_answer",
    "normalize_open_answer",
    "score_classification",
    "score_closed_qa_choice",
    "score_open_qa",
    "token_f1",
]
