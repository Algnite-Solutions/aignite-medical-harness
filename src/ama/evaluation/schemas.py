"""Shared configuration and public per-result contract."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

Dimension = Literal["answer", "grounding", "confidence"]
JudgeMode = Literal["rubric", "medval_risk"]


class DimensionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False


class AnswerConfig(DimensionConfig):
    judge_model: str | None = Field(default=None, min_length=1)
    judge_prompt: JudgeMode = "rubric"


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: AnswerConfig = Field(default_factory=AnswerConfig)
    grounding: DimensionConfig = Field(default_factory=DimensionConfig)
    confidence: DimensionConfig = Field(default_factory=DimensionConfig)


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    episode_id: str
    observation_id: str | None = None
    turn_index: int | None = None
    dimension: Dimension
    evaluator: str
    score: float | None = Field(ge=0, le=1)
    metrics: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RateMetric(BaseModel):
    """Keep the denominator explicit, including when the group is empty."""

    num: int | float
    den: int = Field(ge=0)

    @computed_field
    @property
    def value(self) -> float | None:
        return self.num / self.den if self.den else None
