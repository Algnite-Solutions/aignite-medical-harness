"""Extract the text evidence available before each recorded model request."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from ...trajectory import Message, Trajectory, TurnTrace


@dataclass(frozen=True)
class Checkpoint:
    """A distinct request prefix, or a missing state kept for coverage."""

    observation_id: str
    turn_index: int | None
    evidence: list[dict]
    error: str | None = None


def _evidence(prefix: list[Message]) -> list[dict]:
    # A tool such as list_imaging can add information without releasing a citation ID.
    # Keep tool provenance, excluding assistant prose, decisions and provider metadata.
    requests = {}
    records = []
    for message in prefix:
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or []:
                requests[call["id"]] = call["function"]
        if role not in ("user", "tool"):
            continue
        text = message.get("content")
        if isinstance(text, list):
            if any(part.get("type") != "text" for part in text):
                raise ValueError("unsupported_content")
            text = "\n".join(part["text"] for part in text)
        if not isinstance(text, str):
            raise ValueError("unsupported_content")
        if role == "user":
            records.append({"source": "observation", "text": text})
        else:
            request = requests[message["tool_call_id"]]
            records.append({"source": request["name"], "arguments": request.get("arguments"),
                            "text": text})
    return records


def iter_checkpoints(trajectory: Trajectory) -> Iterator[Checkpoint]:
    """Keep one state per observation and message position, including batched tools.

    A failed request and its retry can share a position. Use the last call index
    for that prefix. Unexecuted observations have no prefix to send to the model.
    """
    observations = trajectory.metadata.get("observations", {})
    calls: dict[str, dict[int, TurnTrace]] = {obs: {} for obs in observations}
    for turn in trajectory.turns:
        calls.setdefault(turn.observation_id, {})[turn.message_index] = turn

    for obs, positions in calls.items():
        if not positions:
            reason = observations[obs].get("termination")
            yield Checkpoint(obs, None, [], "not_executed" if reason == "not_executed" else "missing_history")
        for turn in positions.values():
            index = turn.turn_index
            prefix = trajectory.messages_before(index)
            if not prefix or len(prefix) != turn.message_index:
                yield Checkpoint(obs, index, [], "missing_history")
                continue
            try:
                evidence = _evidence(prefix)
            except ValueError:
                yield Checkpoint(obs, index, [], "unsupported_content")
            except (KeyError, TypeError, AttributeError):
                yield Checkpoint(obs, index, [], "invalid_history")
            else:
                yield Checkpoint(obs, index, evidence, None if evidence else "missing_history")
