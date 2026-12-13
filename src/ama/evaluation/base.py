"""Shared metric interface and prediction type."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from .schemas import EvaluationResult

Decisions = Mapping[str, list[dict[str, Any]]]


class BaseMetric(ABC):
    """Evaluate one prediction against one reference."""

    name: str

    @abstractmethod
    def evaluate(self, prediction: str, reference: str, **context: Any) -> EvaluationResult:
        """Return a score and distinguish invalid answers from valid mistakes."""
