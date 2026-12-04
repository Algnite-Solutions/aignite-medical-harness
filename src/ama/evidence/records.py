"""Shared record format for Grounding writers, source adapters and replay."""

from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Annotated, Callable, Literal, Protocol

from pydantic import ConfigDict, Field, FiniteFloat, JsonValue, StringConstraints, model_validator

from .contracts import Identifier, ImageAnnotation, NonBlankString, _Contract


Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Nonnegative = Annotated[int, Field(ge=0)]
Positive = Annotated[int, Field(gt=0)]
LegacyBox = Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)]


class WholeSelector(_Contract):
    kind: Literal["whole"]


class TextSelector(_Contract):
    kind: Literal["text"]
    start: Nonnegative
    end: Positive
    quote: NonBlankString
    prefix: str = ""
    suffix: str = ""

    @model_validator(mode="after")
    def check_range(self) -> "TextSelector":
        if self.end <= self.start or self.end - self.start != len(self.quote):
            raise ValueError("text offsets must span the quote")
        return self


class JsonSelector(_Contract):
    kind: Literal["json", "jsonl"]
    pointer: str
    row: Positive | None = None

    @model_validator(mode="after")
    def check_pointer(self) -> "JsonSelector":
        if (self.pointer and not self.pointer.startswith("/")) or re.search(r"~(?![01])", self.pointer):
            raise ValueError("invalid JSON Pointer")
        if (self.kind == "jsonl") != (self.row is not None):
            raise ValueError("only JSONL selectors require a row")
        return self


class TableSelector(_Contract):
    kind: Literal["table"]
    row: Positive
    column: Positive | None = None
    sheet: NonBlankString | None = None


class ImageSelector(_Contract):
    kind: Literal["image"]
    size: Annotated[list[Positive], Field(min_length=2, max_length=2)]
    region: Annotated[list[FiniteFloat], Field(min_length=4, max_length=4)] | None = None
    to_original: Annotated[list[FiniteFloat], Field(min_length=6, max_length=6)] | None = None

    @model_validator(mode="after")
    def check_bounds(self) -> "ImageSelector":
        if self.region is not None:
            left, top, right, bottom = self.region
            width, height = self.size
            if not (0 <= left < right <= width and 0 <= top < bottom <= height):
                raise ValueError("image region is out of bounds")
        return self


class ClaimSelector(_Contract):
    kind: Literal["claim"]


class LegacySelector(_Contract):
    """Preserve selectors that still need a format-specific source adapter."""

    model_config = ConfigDict(extra="allow", strict=True)
    kind: Literal["record", "pdf_text", "pdf_ocr", "pdf_table"]


Selector = Annotated[
    WholeSelector | TextSelector | JsonSelector | TableSelector | ImageSelector | ClaimSelector | LegacySelector,
    Field(discriminator="kind"),
]


class EvidenceOrigin(_Contract):
    """Location in an original, versioned dataset material."""

    material_id: NonBlankString
    sha256: Digest
    selector: Selector


class EvidenceSource(EvidenceOrigin):
    """Snapshot sent to the Agent and locations in the original materials."""

    model_config = ConfigDict(extra="allow", strict=True)
    media: NonBlankString
    origins: list[EvidenceOrigin] = Field(default_factory=list)
    original_image_sha256: Digest | None = None
    claim_event_id: Identifier | None = None
    derived_from: list[Identifier] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def migrate_origin(cls, value):
        if not isinstance(value, dict) or "origin" not in value:
            return value
        if "origins" in value:
            raise ValueError("provide either origin or origins")
        migrated = value.copy()
        origin = migrated.pop("origin")
        migrated["origins"] = [] if origin is None else [origin]
        return migrated


class SourceMapper(Protocol):
    """Map a delivered snapshot to its original location using authorized materials."""

    def __call__(self, source: EvidenceSource, read_blob: Callable[[str], bytes], /) -> list[EvidenceOrigin]:
        """Return verified locations, or an empty list if no mapping applies."""
        ...


class GroundingManifest(_Contract):
    model_config = ConfigDict(extra="ignore", strict=True)
    run_id: Identifier
    episode_ids: list[Identifier]
    grounding_schema_version: Positive | None = None
    grounding_events_sha256: Digest | None = None


class RecordEvent(_Contract):
    model_config = ConfigDict(extra="allow", strict=True)
    run_id: Identifier
    episode_id: Identifier
    turn_id: Identifier | None
    agent_id: Identifier
    seq: Positive
    event_id: Identifier
    kind: Identifier


class ReleaseEvent(RecordEvent):
    kind: Literal["release"]
    evidence_id: Identifier
    source: EvidenceSource
    handoff_id: Identifier | None = None
    tool_call_id: Identifier | None = None
    message_sha256: Digest | None = None
    attachment_sha256: Digest | None = None
    marker: str | None = None
    parts: list[str] = Field(default_factory=list)
    part_index: Nonnegative = 0
    image_digest: Digest | None = None


class RequestEvent(RecordEvent):
    kind: Literal["model_request"]
    status: Literal["received", "delivery_unknown"]
    protocol: Identifier
    payload_sha256: Digest
    releases: dict[Identifier, list[Identifier]]
    positions: dict[Identifier, Nonnegative]


class ClaimEvent(RecordEvent):
    """A recorded assertion. Only final replies use part and sentence."""

    kind: Literal["claim"]
    claim: NonBlankString
    evidence_ids: list[Identifier]
    request_id: Identifier | None
    stage: Identifier
    index: Nonnegative
    part: Literal["answer", "reasoning"] | None = None
    sentence: Nonnegative | None = None
    boxes: list[ImageAnnotation | LegacyBox] = Field(default_factory=list)
    extensions: dict[Identifier, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_box_references(self) -> "ClaimEvent":
        if any(isinstance(box, ImageAnnotation) and box.evidence_id not in self.evidence_ids for box in self.boxes):
            raise ValueError("each box must identify a cited image")
        return self


class DelegationEvent(RecordEvent):
    kind: Literal["delegation"]
    job_id: Identifier
    tool_call_id: Identifier


class HandoffEvent(RecordEvent):
    kind: Literal["handoff"]
    job_id: Identifier
    delegation_id: Identifier
    tool_call_id: Identifier
    evidence_ids: list[Identifier]
    submission_sha256: Digest
    response_sha256: Digest


EVENT_MODELS = {
    "release": ReleaseEvent,
    "model_request": RequestEvent,
    "claim": ClaimEvent,
    "delegation": DelegationEvent,
    "handoff": HandoffEvent,
}


class GroundingRecorder(Protocol):
    """Run-owned ledger used by the runner and recording runtime."""

    def store_blob(self, content: bytes) -> str:
        """Store exact bytes and return their SHA-256 digest."""
        ...

    def append(self, episode_id: str, turn_id: str | None, agent_id: str,
               kind: str, **fields: JsonValue) -> str:
        """Assign the run ID and next sequence, append the event, and return its ID."""
        ...


class GroundingInputError(ValueError):
    """The requested run directory has a missing or invalid manifest."""


class GroundingRecords:
    """Read a common event projection from schema 1 or 2."""

    def __init__(self, run_dir: Path):
        try:
            self.manifest = GroundingManifest.model_validate_json((run_dir / "manifest.json").read_bytes())
        except (OSError, ValueError) as exc:
            raise GroundingInputError(f"cannot read run manifest in {run_dir}") from exc
        self.root = run_dir / "grounding"
        self.events: dict[str, RecordEvent] = {}
        version = self.manifest.grounding_schema_version
        self.reason: str | None = None
        if version not in {1, 2}:
            self.reason = "not_recorded" if version is None else "unsupported_schema"
            return
        try:
            self.events = self._load_events()
        except FileNotFoundError:
            self.reason = "missing_events"
        except OSError:
            self.reason = "unreadable_events"
        except (ValueError, TypeError, AttributeError):
            self.reason = "invalid_events"

    def _load_events(self) -> dict[str, RecordEvent]:
        path = self.root / "events.jsonl"
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError("unsafe Grounding event path")
        events = {}
        fingerprint = sha256()
        episodes = set(self.manifest.episode_ids)
        with path.open("rb") as stream:
            for seq, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("kind"), str) or not line.endswith(b"\n"):
                    raise ValueError("invalid Grounding event")
                event = EVENT_MODELS.get(row["kind"], RecordEvent).model_validate(row)
                if (event.run_id != self.manifest.run_id or event.episode_id not in episodes
                        or event.seq != seq or event.event_id != f"evt_{seq}"):
                    raise ValueError("invalid Grounding event identity")
                fingerprint.update(line)
                events[event.event_id] = event
        expected = self.manifest.grounding_events_sha256
        if expected is not None and fingerprint.hexdigest() != expected:
            raise ValueError("Grounding event digest does not match the manifest")
        return events

    def blob(self, digest: str) -> bytes:
        """Read and verify a content address inside the run's blob directory."""
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("invalid blob digest")
        directory = self.root / "blobs"
        path = directory / digest
        if self.root.is_symlink() or directory.is_symlink() or path.is_symlink():
            raise ValueError("unsafe Grounding blob path")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("blob digest mismatch")
        return data
