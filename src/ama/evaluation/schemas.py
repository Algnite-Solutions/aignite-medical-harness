"""Shared Pydantic data contracts for AMA evaluators and scorers."""
from __future__ import annotations

from typing import Any, Self

from pydantic import BaseModel, Field, computed_field


class RateMetric(BaseModel):
    """Store the sum and denominator. An empty group has no mean."""

    num: int | float
    den: int = Field(ge=0)

    @computed_field
    @property
    def value(self) -> float | None:
        return self.num / self.den if self.den else None


# Also allow protocol diagnostics, termination counts and per-pathology counts.
AggregateValue = RateMetric | int | bool | dict[str, RateMetric | int | None] | dict[str, dict[str, int]]


class EvaluationResult(BaseModel):
    """Unified output returned by every BaseMetric implementation."""

    score: float | None = Field(ge=0.0, le=1.0)
    valid_answer: bool
    metrics: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnEvaluation(BaseModel):
    """One expected turn, including failed or unexecuted predictions."""

    turn_id: str
    termination: str
    submitted: bool
    valid_answer: bool
    strict_output_compliance: bool | None = None
    metrics: dict[str, float | bool | None] = Field(default_factory=dict)
    evaluators: dict[str, EvaluationResult] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_row(
        cls, row: dict[str, Any], results: dict[str, EvaluationResult],
        **metadata: Any,
    ) -> Self:
        """Reuse the runner's protocol validation independently of answer correctness."""
        return cls(
            turn_id=row["turn_id"],
            termination=row["termination"],
            submitted=row.get("decision") is not None,
            valid_answer=all(r.valid_answer for r in results.values()),
            strict_output_compliance=(row.get("output_validation") or {}).get("strict_compliance"),
            metrics={name: result.score for name, result in results.items()},
            evaluators=results,
            metadata=metadata,
        )


class EpisodeEvaluation(BaseModel):
    """Use the same turn list for single-turn and multi-turn episodes."""

    turns: list[TurnEvaluation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationReport(BaseModel):
    """Dataset-level report with separately aggregated metrics."""

    scorer: str
    per_episode: dict[str, EpisodeEvaluation]
    aggregate: dict[str, AggregateValue]
