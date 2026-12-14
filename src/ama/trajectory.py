"""Read one episode trajectory per recorded run episode, without opening a dataset."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .data import Decision

# Preserve provider-specific fields, multimodal parts and arbitrary diagnostic payloads.
Message = dict[str, Any]
Event = dict[str, Any]


class TurnTrace(BaseModel):
    """One model request. A failed request has an insertion index but no reply."""

    turn_index: int = Field(ge=0)
    observation_id: str
    message_index: int = Field(ge=0)
    tool_call_ids: list[str] = Field(default_factory=list)


class Trajectory(BaseModel):
    run_id: str
    episode_id: str
    messages: list[Message]
    turns: list[TurnTrace]
    decisions: list[Decision]
    events: list[Event]
    metadata: dict[str, Any] = Field(default_factory=dict)

    def messages_before(self, turn_index: int) -> list[Message]:
        """The prefix available to this call, excluding its reply and subsequent tool results."""
        turn = self.turns[turn_index]
        if turn.turn_index != turn_index:
            raise ValueError("unknown turn index")
        return self.messages[:turn.message_index]

    def evidence_before(self, turn_index: int) -> dict[str, list[int]]:
        """Map released IDs to source message positions, without opening the dataset.

        Diagnostics group events by kind, so event order cannot establish visibility.
        Missing or ambiguous message bindings remain unresolved.
        """
        prefix = self.messages_before(turn_index)
        observations = self.metadata.get("observations", {})
        positions = defaultdict(list)
        for event in self.events:
            if event.get("kind") != "evidence_release":
                continue
            span = observations.get(event.get("turn_id"), {}).get("message_range")
            if not span:
                continue
            start, end = span
            if start >= len(prefix):
                continue
            if event.get("source") == "tool":
                call_id = event.get("tool_call_id")
                matches = [i for i in range(start, min(end, len(prefix)))
                           if prefix[i].get("role") == "tool" and call_id
                           and prefix[i].get("tool_call_id") == call_id]
                if len(matches) != 1:
                    continue
                index = matches[0]
            elif (event.get("source") == "observation" or event.get("origin") == "prefetch") and (
                    start < end and prefix[start].get("role") == "user"):
                index = start
            else:
                continue
            for evidence_id in event.get("evidence_ids", []):
                if index not in positions[evidence_id]:
                    positions[evidence_id].append(index)
        return dict(positions)

    def resolve_citations(self, observation_id: str) -> dict[str, list[int]]:
        """Resolve a submitted decision's citations. Empty lists denote unavailable evidence."""
        decision = next((d for d in self.decisions if d.turn_id == observation_id), None)
        if decision is None:
            raise KeyError("no decision for this observation")
        turn = next((t for t in reversed(self.turns) if t.observation_id == observation_id), None)
        visible = self.evidence_before(turn.turn_index) if turn else {}
        return {key: visible.get(key, []) for key in decision.citations}


class _Manifest(BaseModel):
    """Only the routing information is required. Older runs need no version bump."""

    model_config = ConfigDict(strict=True)
    mode: str
    run_id: str
    episode_ids: list[str]
    expected_turns: dict[str, list[str]]
    child_runs: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_ids(self):
        if self.mode != "run":
            raise ValueError("only ama run records are evaluable")
        ids = self.episode_ids
        if not ids or len(set(ids)) != len(ids) or set(ids) != self.expected_turns.keys():
            raise ValueError("bad manifest episode IDs")
        for obs in self.expected_turns.values():
            if not obs or len(set(obs)) != len(obs):
                raise ValueError("missing or duplicate observation IDs")
        return self


def _rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"invalid row in {path.name}")
                yield row


def _turns(messages: list[Message], events: list[Event], observations: dict) -> list[TurnTrace]:
    # Tool events precede model events in diagnostics, so link via the assistant
    # message, never by adjacency or by counting user messages (e.g. image parts).
    calls = [e for e in events if e.get("kind") == "model_call"]
    if not calls and messages:
        for obs, row in observations.items():
            if span := row.get("message_range"):
                calls.extend({"turn_id": obs, "message_index": i}
                             for i in range(*span) if messages[i].get("role") == "assistant")
    turns = []
    for index, event in enumerate(calls):
        obs, pos = event.get("turn_id"), event.get("message_index")
        if not isinstance(obs, str) or obs not in observations or type(pos) is not int or pos < 0:
            raise ValueError("invalid model call binding")
        ids = []
        if messages:
            start, end = observations[obs].get("message_range", (0, len(messages)))
            if not start <= pos <= end:
                raise ValueError("model call outside its recorded message range")
        # A failed call has no assistant reply. A retry may reuse its position.
        if messages and not event.get("error"):
            if pos == end or messages[pos].get("role") != "assistant":
                raise ValueError("model call outside its recorded assistant messages")
            tools = messages[pos].get("tool_calls")
            if isinstance(tools, list):
                ids = [c["id"] for c in tools if isinstance(c, dict) and isinstance(c.get("id"), str)]
        turns.append(TurnTrace(turn_index=index, observation_id=obs,
                               message_index=pos, tool_call_ids=ids))
    return turns


class TrajectoryReader:
    """Read the parent snapshots in manifest order, including unexecuted observations."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.manifest = json.loads((self.run_dir / "manifest.json").read_text(encoding="utf-8"))
        self._run = _Manifest.model_validate(self.manifest)

    def read(self) -> list[Trajectory]:
        return list(self)

    def __iter__(self) -> Iterator[Trajectory]:
        run = self._run
        path = self.run_dir / "messages.json"
        messages = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(messages, dict) or messages.keys() - run.expected_turns.keys():
            raise ValueError("unknown message episode")
        records = {}
        for row in _rows(self.run_dir / "decisions.jsonl"):
            eid, obs = row.get("episode_id"), row.get("turn_id")
            if not isinstance(eid, str) or obs not in run.expected_turns.get(eid, ()) or (eid, obs) in records:
                raise ValueError("duplicate or unknown decision observation")
            if not isinstance(row.get("termination"), str):
                raise ValueError("missing decision termination")
            records[eid, obs] = row

        events = defaultdict(list)
        diagnostics = self.run_dir / "diagnostics.jsonl"
        if diagnostics.exists():
            for event in _rows(diagnostics):
                eid = event.get("episode_id")
                if eid is None:  # run-level diagnostics
                    continue
                if not isinstance(eid, str) or eid not in run.expected_turns:
                    raise ValueError("unknown event episode")
                # Recovery merges all attempts' events but only the selected messages
                # and decisions. Compare suffixes so copied runs remain portable.
                if source := event.get("attempt_source"):
                    selected = Path(run.child_runs.get(eid, "")).parts
                    if not selected or not isinstance(source, str) or Path(source).parts[-len(selected):] != selected:
                        continue
                events[eid].append(event)

        for eid in run.episode_ids:
            history = messages.get(eid, [])
            if not isinstance(history, list) or not all(isinstance(m, dict) for m in history):
                raise ValueError("invalid episode message history")
            observations, decisions = {}, []
            last_end = 0
            for obs in run.expected_turns[eid]:
                row = records.get((eid, obs), {"termination": "not_executed"})
                if row.get("decision") is not None:
                    decision = Decision.model_validate(row["decision"])
                    if decision.turn_id != obs:
                        raise ValueError("decision does not match observation")
                    decisions.append(decision)
                if eid in messages and "message_range" in row:
                    span = row["message_range"]
                    if not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span):
                        raise ValueError("invalid message range")
                    start, end = span
                    if not last_end <= start <= end <= len(history):
                        raise ValueError("invalid or overlapping message range")
                    last_end = end
                observations[obs] = {k: v for k, v in row.items()
                                     if k not in {"decision", "reply", "episode_id", "turn_id"}}
            yield Trajectory(
                run_id=run.run_id, episode_id=eid, messages=history,
                turns=_turns(history, events[eid], observations), decisions=decisions,
                events=events[eid], metadata={"observations": observations,
                                            "has_messages": eid in messages},
            )
