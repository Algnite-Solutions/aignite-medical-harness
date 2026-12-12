"""Single-answer evaluation and dataset-level scoring interfaces."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from ..data import Dataset
from .schemas import AggregateValue, EpisodeEvaluation, EvaluationResult, RateMetric, ScorerReport

Decisions = Mapping[str, list[dict[str, Any]]]


class BaseEvaluator(ABC):
    """Evaluate one prediction against one reference."""

    name: str

    @abstractmethod
    def evaluate(self, prediction: str, reference: str, **context: Any) -> EvaluationResult:
        """Return a score and distinguish invalid answers from valid mistakes."""


class BaseScorer(ABC):
    """Score a dataset, counting missing or failed predictions in the denominator."""

    name: str
    primary_metric: str
    supports_judge: bool = False

    def answer_text(self, answer: object) -> str:
        """Return the text eligible for OpenQA scoring. Structured tasks select their own field."""
        return answer if isinstance(answer, str) else ""

    @abstractmethod
    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Return a typed report for all expected turns."""

    def __call__(self, dataset: Dataset, decisions: Decisions, **kwargs: Any) -> dict[str, Any]:
        """Keep the registry and CLI boundary compatible with JSON consumers."""
        return self.score(dataset, decisions, **kwargs).model_dump(mode="json")

    def _report(
        self,
        per_episode: dict[str, EpisodeEvaluation],
        aggregate: dict[str, AggregateValue],
        *,
        primary_metric: str | None = None,
        primary_rate: RateMetric | None = None,
    ) -> ScorerReport:
        """Average over expected turns unless the protocol supplies a different primary rate."""
        turns = [turn for episode in per_episode.values() for turn in episode.turns]
        total = len(turns)
        primary = self.primary_metric if primary_metric is None else primary_metric
        if primary_rate is None:
            primary_rate = RateMetric(num=sum(t.primary_score for t in turns), den=total)
        return ScorerReport(
            scorer=self.name,
            primary_metric=primary,
            per_episode=per_episode,
            aggregate={
                **aggregate,
                primary: primary_rate,
                "valid_answer_rate": RateMetric(num=sum(t.valid_answer for t in turns), den=total),
                "completion": RateMetric(num=sum(t.submitted for t in turns), den=total),
            },
        )
