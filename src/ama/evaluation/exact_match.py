"""Exact-match metric for normalized text answers."""
from __future__ import annotations


def exact_match(prediction: str, reference: str) -> int:
    """Compare normalized text. Two empty strings do not count as a hit."""
    return int(bool(prediction) and prediction == reference)
