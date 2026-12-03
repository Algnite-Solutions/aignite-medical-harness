"""Payload contracts for Grounding tool calls, replies, and offline evaluation."""

from pathlib import Path
from typing import Annotated, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

from ..data import Decision


NonBlankString = Annotated[str, StringConstraints(pattern=r"\S")]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Claim(_Contract):
    """One assertion and its verbatim evidence IDs."""

    claim: NonBlankString
    evidence_ids: list[NonBlankString]


class RecordClaimsRequest(_Contract):
    """Arguments of the `record_claims` tool."""

    claims: list[Claim]


class RecordClaimsResult(_Contract):
    """Success payload with one newly assigned evidence ID per recorded claim."""

    recorded: int = Field(ge=0)
    evidence_ids: list[NonBlankString]

    @model_validator(mode="after")
    def match_recorded_count(self) -> "RecordClaimsResult":
        if self.recorded != len(self.evidence_ids):
            raise ValueError("recorded must match the number of evidence IDs")
        return self


class GroundedAnswer(_Contract):
    """A dataset-defined answer, including null to abstain."""

    value: JsonValue
    evidence_ids: list[NonBlankString]


class GroundedReasoning(_Contract):
    """An individual reasoning unit with its own citations."""

    text: NonBlankString
    evidence_ids: list[NonBlankString]


class GroundedReply(_Contract):
    """Canonical final reply when claim-level Grounding is enabled."""

    answer: GroundedAnswer
    reasoning: list[GroundedReasoning] = Field(min_length=1)

    def to_decision(self, turn_id: str) -> Decision:
        """Keep the existing dataset answer shape and collect citations in order."""
        citations = list(self.answer.evidence_ids)
        for unit in self.reasoning:
            citations.extend(unit.evidence_ids)
        return Decision(
            turn_id=turn_id,
            answer=self.answer.value,
            citations=list(dict.fromkeys(citations)),
            reasoning_summary="\n".join(unit.text for unit in self.reasoning),
        )


class GroundingEvalResult(_Contract):
    """Run-level status for deterministic replay and record availability."""

    run_id: NonBlankString
    review_status: Literal["replay_only", "not_recorded", "incomplete"]
    review_reason: NonBlankString | None = None

    @model_validator(mode="after")
    def require_unavailable_reason(self) -> "GroundingEvalResult":
        if self.review_status != "replay_only" and self.review_reason is None:
            raise ValueError("unavailable Grounding records require a review_reason")
        return self


class GroundingEvaluator(Protocol):
    """Backend called by the planned explicit Grounding mode of `ama eval`."""

    def __call__(self, run_dir: Path) -> GroundingEvalResult:
        """Replay recorded Grounding material for a run."""
        ...
