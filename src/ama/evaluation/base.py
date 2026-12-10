"""Abstract base classes for AMA single-answer evaluators and dataset scorers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from .schemas import EvaluationResult, ScorerReport

if TYPE_CHECKING:
    from ..data import Dataset

Pred = TypeVar("Pred", contravariant=True)
Ref = TypeVar("Ref", contravariant=True)

# btw，之前只学了C++中的面向对象程序设计，老师强调了以后我又去类比学习了一下
class BaseEvaluator(ABC):
    """Abstract base class for single-prediction evaluators."""

    name: str

    # 这段语法类似于C++中的 virtual EvaluationResult evaluate(...) = 0
    @abstractmethod
    def evaluate(
        self,
        prediction: str,
        reference: str,
        **context: Any,
    ) -> EvaluationResult:
        """Evaluate one prediction against one reference."""


class BaseScorer(ABC):
    """Abstract base class for dataset-level scorers."""

    name: str
    primary_metric: str
    supports_judge: bool = False

    @abstractmethod
    def score(
        self,
        dataset: Dataset,
        decisions: Mapping[str, list[dict[str, Any]]],
        *,
        histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Score all expected turns of a dataset against reference targets."""

# Temporary compatibility during migration; remove once callers migrate to BaseEvaluator.
class Metric(Protocol[Pred, Ref]):
    """Deprecated callable protocol replaced by BaseEvaluator."""

    def __call__(self, prediction: Pred, reference: Ref, /) -> float: ...