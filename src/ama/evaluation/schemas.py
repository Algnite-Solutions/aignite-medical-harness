"""Shared Pydantic data contracts for AMA evaluators and scorers."""
from __future__ import annotations
from typing import Any #给metadata准备的字段
from pydantic import BaseModel, Field, computed_field

# For a whole set of tasks(overall eval)
class RateMetric(BaseModel):
    """Aggregate fraction preserving numerator, denominator, and scalar value."""

    num: int | float
    den: int = Field(ge=0)

    # 以后只用写RateMetric(num=1, den=2)就可以了，杜绝了传矛盾value的问题
    @computed_field
    @property
    def value(self) -> float | None:
        return (self.num / self.den) if self.den else None

# For a single task
class EvaluationResult(BaseModel):
    """Unified output returned by every BaseEvaluator implementation."""

    score: float = Field(ge=0.0, le=1.0)
    valid_answer: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

# 这一个turn的成绩单
class TurnEvaluation(BaseModel):
    """Unified per-turn evaluation record shared across all scorers."""

    turn_id: str
    termination: str
    submitted: bool
    valid_answer: bool
    strict_output_compliance: bool | None = None
    primary_score: float | None = None
    metrics: dict[str, float | bool | None] = Field(default_factory=dict)
    evaluators: dict[str, EvaluationResult] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

# 容纳某一个具体的病例
class EpisodeEvaluation(BaseModel):
    """Unified per-episode container always storing a list of turn evaluations."""

    turns: list[TurnEvaluation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

# 整套数据集的最终报告
class ScorerReport(BaseModel):
    """Unified dataset-level scoring report returned by every BaseScorer."""

    scorer: str
    primary_metric: str
    per_episode: dict[str, EpisodeEvaluation]
    aggregate: dict[str, Any]