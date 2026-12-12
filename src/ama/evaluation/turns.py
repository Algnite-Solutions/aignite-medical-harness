"""Shared turn alignment and label validation helpers for dataset scorers."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from ..data import Dataset, Episode
from .base import Decisions


def expected_rows(episode: Episode, decisions: Decisions) -> list[dict[str, Any]]:
    """Missing/failed answers remain in the expected-turn denominator."""
    indexed = {row["turn_id"]: row for row in decisions.get(episode.id, [])}
    return [{"turn_id": turn.id, "decision": None, "termination": "not_executed",
             "model_calls": 0, "usage": None, "duration_ms": 0,
             **indexed.get(turn.id, {})} for turn in episode.turns]


def iter_turns(
    dataset: Dataset, decisions: Decisions,
) -> Iterator[tuple[str, dict[str, Any], dict[str, Any], object]]:
    """Match each prediction to one expected turn and keep missing predictions."""
    if decisions.keys() - {episode.id for episode in dataset.episodes}:
        raise ValueError("unknown prediction episode")
    for episode in dataset.episodes:
        expected = {turn.id for turn in episode.turns}
        seen = set()
        for row in decisions.get(episode.id, []):
            turn = row.get("turn_id")
            if not isinstance(turn, str) or turn not in expected or turn in seen:
                raise ValueError(f"duplicate or unknown prediction turn: {episode.id}")
            seen.add(turn)
        target = dataset.targets.get(episode.id)
        for row in expected_rows(episode, decisions):
            turn = row["turn_id"]
            if target is None or turn not in target.turns:
                raise ValueError(f"missing target: {episode.id}/{turn}")
            decision = row["decision"]
            answer = decision.get("answer") if isinstance(decision, dict) else None
            yield episode.id, row, target.turns[turn], answer


def validate_labels(values: object) -> list[str]:
    """Validate that label/option lists contain at least two distinct nonempty strings."""
    if (
        not isinstance(values, list)
        or len(values) < 2
        or any(not isinstance(v, str) or not v.strip() for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError("expected at least two distinct nonempty labels")
    return values
