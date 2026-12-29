"""Shared configuration and public per-result contract."""
from __future__ import annotations

from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

Dimension = Literal["answer", "grounding", "confidence"]
PromptKey = Literal["diagnosis", "grounding", "confidence"]


class DimensionConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    enabled: bool = False
    prompt_key: ClassVar[PromptKey]
    judge_model: str | None = Field(default=None, min_length=1)
    judge_prompt: Literal["rubric"] = "rubric"


class AnswerConfig(DimensionConfig):
    prompt_key = "diagnosis"


class GroundingConfig(DimensionConfig):
    prompt_key = "grounding"
    protocol: Literal["received_atomic_v0", "cited_target_v1"] = "received_atomic_v0"
    structured_output: bool = False


class ConfidenceConfig(DimensionConfig):
    prompt_key = "confidence"
    method: Literal["online", "post_hoc"] = "post_hoc"


class EvaluationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: AnswerConfig = Field(default_factory=AnswerConfig)
    grounding: GroundingConfig = Field(default_factory=GroundingConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)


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

    @property
    def incomplete(self) -> bool:
        """A deliberate Grounding skip leaves the score empty without failing the run."""
        return self.score is None and not (self.dimension == "grounding" and self.metadata.get("skip_reason"))


class RateMetric(BaseModel):
    """Keep the denominator explicit, including when the group is empty."""

    num: int | float
    den: int = Field(ge=0)

    @computed_field
    @property
    def value(self) -> float | None:
        return self.num / self.den if self.den else None
