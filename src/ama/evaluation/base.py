"""Base protocol for AMA evaluation metrics."""
from __future__ import annotations

from typing import Protocol, TypeVar

Pred = TypeVar("Pred", contravariant=True)
Ref = TypeVar("Ref", contravariant=True)


class Metric(Protocol[Pred, Ref]):
    """Callable scoring a prediction against a reference."""

    def __call__(self, prediction: Pred, reference: Ref, /) -> float: ...
