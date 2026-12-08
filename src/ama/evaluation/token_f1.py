"""Token-level F1 metric for normalized text answers."""
from __future__ import annotations

from collections import Counter


def token_f1(prediction: str, reference: str) -> float:
    """Token overlap for already normalized answers, including repeated words."""
    pred, gold = Counter(prediction.split()), Counter(reference.split())
    if not pred or not gold:
        return 0.0
    overlap = sum((pred & gold).values())
    return 2 * overlap / (sum(pred.values()) + sum(gold.values()))
