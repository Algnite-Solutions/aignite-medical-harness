"""Payload contracts for Grounding tool calls, replies, and offline evaluation."""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints, model_validator

from ..decisions import normalize_decision


NonBlankString = Annotated[str, StringConstraints(pattern=r"\S")]
Identifier = Annotated[str, StringConstraints(pattern=r"^\S+$")]


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Claim(_Contract):
    """One assertion and its verbatim evidence IDs."""

    claim: NonBlankString
    evidence_ids: list[Identifier]


class RecordClaimsRequest(_Contract):
    """Arguments of the `record_claims` tool."""

    claims: list[Claim] = Field(min_length=1)


class RecordClaimsResult(_Contract):
    """Success payload with one newly assigned evidence ID per recorded claim."""

    recorded: int = Field(gt=0)
    evidence_ids: list[Identifier]

    @model_validator(mode="after")
    def match_recorded_count(self) -> "RecordClaimsResult":
        if self.recorded != len(self.evidence_ids):
            raise ValueError("recorded must match the number of evidence IDs")
        if len(set(self.evidence_ids)) != self.recorded:
            raise ValueError("recorded claims must have distinct evidence IDs")
        return self


class GroundedAnswer(_Contract):
    """A dataset-defined answer, including null to abstain."""

    value: JsonValue
    evidence_ids: list[Identifier]


class Box(_Contract):
    """Half-open image coordinates in pixels, scoped to one cited image."""

    left: int = Field(ge=0)
    top: int = Field(ge=0)
    right: int = Field(gt=0)
    bottom: int = Field(gt=0)

    @model_validator(mode="after")
    def check_area(self) -> "Box":
        if self.left >= self.right or self.top >= self.bottom:
            raise ValueError("box must have positive area")
        return self


class ImageAnnotation(_Contract):
    evidence_id: Identifier
    region: Box


class GroundedReasoning(_Contract):
    """An individual reasoning unit with its own citations."""

    text: NonBlankString
    evidence_ids: list[Identifier]
    boxes: list[ImageAnnotation] = Field(default_factory=list)
    extensions: dict[Identifier, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_box_references(self) -> "GroundedReasoning":
        if any(box.evidence_id not in self.evidence_ids for box in self.boxes):
            raise ValueError("each box must identify a cited image")
        return self


class ClaimUnit(Claim):
    """Normalized assertion. The ledger stores process units with stage="process"."""

    part: Literal["process", "answer", "reasoning"]
    index: int = Field(ge=0)
    boxes: list[ImageAnnotation] = Field(default_factory=list)
    extensions: dict[Identifier, JsonValue] = Field(default_factory=dict)


class GroundedReply(_Contract):
    """Canonical final reply when claim-level Grounding is enabled."""

    answer: GroundedAnswer
    reasoning: list[GroundedReasoning] = Field(min_length=1)

    @model_validator(mode="after")
    def check_abstention(self) -> "GroundedReply":
        if self.answer.value is None and any(
            unit.evidence_ids for unit in [self.answer, *self.reasoning]
        ):
            raise ValueError("an abstention must have empty evidence IDs in every unit")
        return self

    def to_claims(self) -> list[ClaimUnit]:
        """Keep citations, locations and extensions attached to their units."""
        units = [
            ClaimUnit(
                part="reasoning", index=index, claim=unit.text, evidence_ids=unit.evidence_ids,
                boxes=unit.boxes, extensions=unit.extensions,
            )
            for index, unit in enumerate(self.reasoning)
        ]
        if self.answer.value is not None:
            value = self.answer.value
            text = value if isinstance(value, str) and value.strip() else json.dumps(value, ensure_ascii=False)
            units.insert(0, ClaimUnit(part="answer", index=0, claim=text, evidence_ids=self.answer.evidence_ids))
        return units

    def normalize(self, turn_id: str, visible: set[str]) -> tuple[dict, dict]:
        """Adapt to AMA V3. The runner supplies the turn ID and visible IDs."""
        citations = dict.fromkeys(eid for unit in self.to_claims() for eid in unit.evidence_ids)
        wire = {
            "answer": self.answer.value,
            "citations": list(citations),
            "reasoning_summary": "\n".join(unit.text for unit in self.reasoning),
        }
        return normalize_decision(json.dumps(wire, ensure_ascii=False), turn_id, visible, version=3)
