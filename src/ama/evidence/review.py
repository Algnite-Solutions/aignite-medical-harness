"""Query request-scoped evidence and replay a run without model calls."""

import base64
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from typing import Literal

from pydantic import Field, JsonValue, model_validator

from .contracts import Identifier, ImageAnnotation, _Contract
from .records import (
    ClaimEvent, DelegationEvent, EvidenceOrigin, EvidenceSource, GroundingRecords, HandoffEvent,
    ImageSelector, JsonSelector, ReleaseEvent, RequestEvent, Selector, SourceMapper, TableSelector, TextSelector,
)


OriginStatus = Literal["resolved", "unsupported", "unavailable"]


class OriginBinding(_Contract):
    origin: EvidenceOrigin
    status: OriginStatus


class EvidenceBinding(_Contract):
    evidence_id: Identifier
    visibility: Literal["confirmed", "not_visible", "unconfirmed"]
    release_ids: list[Identifier] = Field(default_factory=list)
    source: EvidenceSource | None = None
    source_status: Literal["resolved", "missing", "invalid", "ambiguous", "unsupported", "unavailable"] = "unavailable"
    origins: list[OriginBinding] = Field(default_factory=list)
    origin_status: OriginStatus | Literal["not_mapped"] = "not_mapped"
    claim_event_id: Identifier | None = None
    handoff_status: Literal["direct", "verified", "missing", "ambiguous"] | None = None
    handoff_id: Identifier | None = None
    child_claim_ids: list[Identifier] = Field(default_factory=list)


class LegacyBoxImage(_Contract):
    status: Literal["associated", "unconfirmed"]
    evidence_id: Identifier | None = None


class ClaimReplay(_Contract):
    claim: ClaimEvent
    request_status: Literal["verified", "logical", "unavailable"]
    cited: list[EvidenceBinding]
    received: list[EvidenceBinding]
    unconfirmed_received_ids: list[Identifier] = Field(default_factory=list)
    legacy_box_image: LegacyBoxImage | None = None


class ReviewSummary(_Contract):
    claims: int = Field(ge=0)
    citations: int = Field(ge=0)
    confirmed_citations: int = Field(ge=0)
    resolved_citations: int = Field(ge=0)


class GroundingReviewReport(_Contract):
    schema_version: Literal[1] = 1
    run_id: Identifier
    ledger_version: int | None
    status: Literal["complete", "not_recorded", "incomplete"]
    reason: Identifier | None = None
    summary: ReviewSummary
    claims: list[ClaimReplay]
    extensions: dict[Identifier, JsonValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_reason(self) -> "GroundingReviewReport":
        if (self.status == "complete") != (self.reason is None):
            raise ValueError("an unavailable or incomplete review requires a reason")
        return self


def _image_digest(part):
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        return None
    try:
        return sha256(base64.b64decode(url.split(";base64,", 1)[1], validate=True)).hexdigest()
    except ValueError:
        return None


def _sent(messages, position, release):
    """Check the saved wire content against the release binding."""
    if position is None or position >= len(messages):
        return False
    message = messages[position]
    if release.tool_call_id:
        call_id = message.get("call_id", message.get("tool_call_id"))
        body = message.get("output", message.get("content"))
        if (call_id != release.tool_call_id or not isinstance(body, str)
                or sha256(body.encode()).hexdigest() != release.message_sha256):
            return False
        if release.attachment_sha256 is None:
            return True
        for later in messages[position + 1:]:
            parts = later.get("content")
            if later.get("role") != "user" or not isinstance(parts, list):
                continue
            for marker, image in zip(parts, parts[1:]):
                label = marker.get("text")
                if (isinstance(label, str) and label.startswith(f"Tool image: call_id={call_id}, ")
                        and _image_digest(image) == release.attachment_sha256):
                    return True
        return False
    parts = message.get("content")
    if not isinstance(parts, list) or release.marker is None:
        return False
    expected = [release.marker, *release.parts]
    end = release.part_index + len(expected)
    if [part.get("text") for part in parts[release.part_index:end]] != expected:
        return False
    return release.image_digest is None or end < len(parts) and _image_digest(parts[end]) == release.image_digest


def _needs_selector_adapter(selector: Selector) -> bool:
    return selector.kind in {"record", "pdf_text", "pdf_ocr", "pdf_table"} or (
        isinstance(selector, TableSelector) and selector.sheet is not None
    )


def _verify_selector(raw, selector):
    if isinstance(selector, TextSelector):
        text = raw.decode("utf-8")
        if (text[selector.start:selector.end] != selector.quote
                or not text[:selector.start].endswith(selector.prefix)
                or not text[selector.end:].startswith(selector.suffix)):
            raise ValueError("text selector differs from the recorded bytes")
    elif isinstance(selector, JsonSelector):
        value = json.loads(raw if selector.row is None else raw.splitlines()[selector.row - 1])
        for token in selector.pointer.split("/")[1:]:
            key = token.replace("~1", "/").replace("~0", "~")
            if isinstance(value, list):
                if not re.fullmatch(r"0|[1-9][0-9]*", key):
                    raise ValueError("invalid JSON Pointer array index")
                value = value[int(key)]
            else:
                value = value[key]
    elif isinstance(selector, ImageSelector):
        from PIL import Image

        with Image.open(BytesIO(raw)) as image:
            if list(image.size) != selector.size:
                raise ValueError("image dimensions differ from the recorded bytes")
    elif isinstance(selector, TableSelector) and selector.sheet is None:
        row = next(
            (row for index, row in enumerate(csv.reader(StringIO(raw.decode("utf-8-sig"))), 1)
             if index == selector.row), None,
        )
        if row is None or (selector.column is not None and len(row) < selector.column):
            raise ValueError("table selector is out of bounds")


def _image_origin(records, source):
    selector = source.selector
    if source.original_image_sha256 is None:
        raise ValueError("image transform requires an original snapshot")
    raw = records.blob(source.original_image_sha256)
    from PIL import Image

    a, b, c, d, e, f = selector.to_original
    if a * e == b * d:
        raise ValueError("singular image transform")
    left, top, right, bottom = selector.region or [0, 0, *selector.size]
    corners = [(a * x + b * y + c, d * x + e * y + f) for x in (left, right) for y in (top, bottom)]
    xs, ys = zip(*corners)
    with Image.open(BytesIO(raw)) as original:
        locator = ImageSelector(
            kind="image", size=list(original.size), region=[min(xs), min(ys), max(xs), max(ys)],
        )
    return EvidenceOrigin(
        material_id=source.material_id, sha256=source.original_image_sha256, selector=locator,
    )


def _legacy_box_image(claim: ClaimEvent, cited: list[EvidenceBinding]) -> LegacyBoxImage | None:
    if not any(not isinstance(box, ImageAnnotation) for box in claim.boxes):
        return None
    images = {
        binding.evidence_id for binding in cited
        if binding.source is not None and (
            isinstance(binding.source.selector, ImageSelector) or binding.source.media.startswith("image/")
        )
    }
    if len(images) == 1 and all(binding.source_status == "resolved" for binding in cited):
        return LegacyBoxImage(status="associated", evidence_id=next(iter(images)))
    return LegacyBoxImage(status="unconfirmed")


class GroundingQuery:
    """Ask what an assertion cited and what material its request received."""

    def __init__(self, records: GroundingRecords, *, source_mapper: SourceMapper | None = None):
        self.records = records
        self.source_mapper = source_mapper

    def lookup(self, episode_id: str, claim_id: str) -> ClaimReplay:
        claim = self.records.events.get(claim_id)
        if not isinstance(claim, ClaimEvent) or claim.episode_id != episode_id:
            raise ValueError("unknown claim in the requested episode")
        request = self.records.events.get(claim.request_id)
        if (isinstance(request, RequestEvent) and (request.status == "received" or request.protocol == "logical")
                and request.seq < claim.seq and request.episode_id == claim.episode_id
                and request.agent_id == claim.agent_id and request.turn_id == claim.turn_id):
            try:
                payload = json.loads(self.records.blob(request.payload_sha256))
                messages = payload.get("messages", payload.get("input"))
                if isinstance(messages, list) and all(isinstance(message, dict) for message in messages):
                    ids = dict.fromkeys([*claim.evidence_ids, *request.releases])
                    bindings = {eid: self._binding(eid, request, messages) for eid in ids}
                    cited = [bindings[eid] for eid in claim.evidence_ids]
                    return ClaimReplay(
                        claim=claim, request_status="logical" if request.protocol == "logical" else "verified",
                        cited=cited,
                        received=[bindings[eid] for eid in request.releases if bindings[eid].release_ids],
                        unconfirmed_received_ids=[
                            eid for eid in request.releases if bindings[eid].visibility != "confirmed"
                        ],
                        legacy_box_image=_legacy_box_image(claim, cited),
                    )
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        cited = [EvidenceBinding(evidence_id=eid, visibility="unconfirmed") for eid in claim.evidence_ids]
        return ClaimReplay(
            claim=claim, request_status="unavailable",
            cited=cited, received=[], legacy_box_image=_legacy_box_image(claim, cited),
        )

    def _binding(self, eid, request, messages):
        candidate_ids = request.releases.get(eid, [])
        releases = []
        for release_id in dict.fromkeys(candidate_ids):
            release = self.records.events.get(release_id)
            if (isinstance(release, ReleaseEvent) and release.evidence_id == eid
                    and release.seq < request.seq and release.episode_id == request.episode_id
                    and release.agent_id == request.agent_id
                    and _sent(messages, request.positions.get(release_id), release)):
                releases.append(release)
        if not releases:
            return EvidenceBinding(
                evidence_id=eid, visibility="unconfirmed" if candidate_ids or request.protocol == "logical"
                else "not_visible",
            )
        binding = EvidenceBinding(
            evidence_id=eid, visibility="unconfirmed" if request.protocol == "logical" else "confirmed",
            release_ids=[release.event_id for release in releases],
        )
        self._bind_handoff(binding, releases)
        source = releases[0].source
        if any(release.source != source for release in releases[1:]):
            binding.source_status = "ambiguous"
            return binding
        binding.source = source
        try:
            raw = self.records.blob(source.sha256)
            if _needs_selector_adapter(source.selector):
                binding.source_status = "unsupported"
            elif source.selector.kind == "claim":
                self._bind_claim(binding, source, raw, request)
            else:
                _verify_selector(raw, source.selector)
                binding.source_status = "resolved"
        except FileNotFoundError:
            binding.source_status = "missing"
        except ImportError:
            binding.source_status = "unsupported"
        except (ValueError, OSError, KeyError, IndexError, TypeError):
            binding.source_status = "invalid"
        self._bind_origin(binding, source)
        return binding

    def _bind_origin(self, binding: EvidenceBinding, source: EvidenceSource) -> None:
        mapped: list[EvidenceOrigin] = []
        statuses: set[OriginStatus] = set()
        can_map_snapshot = binding.source_status in {"resolved", "unsupported"}
        try:
            if can_map_snapshot and self.source_mapper is not None:
                candidates = self.source_mapper(source, self.records.blob)
                if not isinstance(candidates, list) or any(not isinstance(item, EvidenceOrigin) for item in candidates):
                    raise TypeError("a SourceMapper must return a list of EvidenceOrigin")
                mapped = candidates
        except ImportError:
            statuses.add("unsupported")
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            statuses.add("unavailable")

        binding.origins = [self._origin_binding(origin, mapped=True) for origin in mapped]
        binding.origins.extend(
            self._origin_binding(origin, mapped=False) for origin in source.origins if origin not in mapped
        )
        if (can_map_snapshot and not binding.origins and not statuses
                and isinstance(source.selector, ImageSelector) and source.selector.to_original):
            try:
                binding.origins.append(OriginBinding(origin=_image_origin(self.records, source), status="resolved"))
            except ImportError:
                statuses.add("unsupported")
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                statuses.add("unavailable")
        statuses.update(item.status for item in binding.origins)
        binding.origin_status = next(
            (status for status in ("unavailable", "unsupported", "resolved") if status in statuses), "not_mapped",
        )

    def _origin_binding(self, origin: EvidenceOrigin, *, mapped: bool) -> OriginBinding:
        status: OriginStatus = "resolved"
        try:
            raw = self.records.blob(origin.sha256)
            if not mapped:
                if _needs_selector_adapter(origin.selector):
                    status = "unsupported"
                else:
                    _verify_selector(raw, origin.selector)
        except ImportError:
            status = "unsupported"
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            status = "unavailable"
        return OriginBinding(origin=origin, status=status)

    def _bind_claim(self, binding, source, raw, request):
        prior = self.records.events.get(source.claim_event_id)
        if (not isinstance(prior, ClaimEvent) or prior.episode_id != request.episode_id
                or prior.seq >= request.seq
                or prior.agent_id != request.agent_id and prior.event_id not in binding.child_claim_ids
                or source.derived_from != prior.evidence_ids
                or json.loads(raw) != {"claim": prior.claim, "evidence_ids": prior.evidence_ids}):
            raise ValueError("claim evidence differs from the recorded assertion")
        binding.claim_event_id = prior.event_id
        binding.source_status = "resolved"

    def _bind_handoff(self, binding, releases):
        ids = {release.handoff_id for release in releases}
        if ids == {None}:
            binding.handoff_status = "direct"
        elif len(ids) != 1:
            binding.handoff_status = "ambiguous"
        else:
            binding.handoff_id = next(iter(ids))
            binding.handoff_status = "missing"
            handoff = self.records.events.get(binding.handoff_id)
            if not isinstance(handoff, HandoffEvent):
                return
            delegation = self.records.events.get(handoff.delegation_id)
            if (not isinstance(delegation, DelegationEvent) or delegation.seq >= handoff.seq
                    or delegation.job_id != handoff.job_id or delegation.tool_call_id != handoff.tool_call_id
                    or delegation.episode_id != handoff.episode_id or delegation.agent_id != handoff.agent_id
                    or binding.evidence_id not in handoff.evidence_ids
                    or any(release.seq <= handoff.seq or release.episode_id != handoff.episode_id
                           or release.agent_id != handoff.agent_id or release.tool_call_id != handoff.tool_call_id
                           or release.message_sha256 != handoff.response_sha256 for release in releases)):
                return
            try:
                json.loads(self.records.blob(handoff.submission_sha256))
                self.records.blob(handoff.response_sha256)
            except (ValueError, OSError):
                return
            binding.handoff_status = "verified"
            binding.child_claim_ids = [
                event.event_id for event in self.records.events.values()
                if isinstance(event, ClaimEvent) and event.stage == "sealed" and event.episode_id == handoff.episode_id
                and event.agent_id == handoff.job_id and delegation.seq < event.seq < handoff.seq
            ]


def review_grounding(run_dir: Path, *, source_mapper: SourceMapper | None = None) -> GroundingReviewReport:
    """Read and review a run. Raise GroundingInputError for an invalid manifest."""
    records = GroundingRecords(run_dir)
    query = GroundingQuery(records, source_mapper=source_mapper)
    rows = [
        query.lookup(event.episode_id, event.event_id)
        for event in records.events.values() if isinstance(event, ClaimEvent) and event.stage != "submission_attempt"
    ]
    cited = [binding for row in rows for binding in row.cited]
    reason = records.reason
    if not reason and any(row.request_status == "unavailable" for row in rows):
        reason = "request_unavailable"
    if not reason and any(row.request_status == "logical" for row in rows):
        reason = "request_logical"
    if not reason and any(
        event.kind == "invalid_claims" and event.model_extra.get("stage") == "final"
        for event in records.events.values()
    ):
        reason = "invalid_final_claims"
    if not reason and (any(row.unconfirmed_received_ids for row in rows) or any(
        binding.source_status in {"missing", "invalid", "ambiguous"}
        or binding.origin_status == "unavailable" or binding.handoff_status in {"missing", "ambiguous"}
        for row in rows for binding in row.received
    )):
        reason = "evidence_unavailable"
    status = "not_recorded" if reason == "not_recorded" else "incomplete" if reason else "complete"
    summary = ReviewSummary(
        claims=len(rows), citations=len(cited),
        confirmed_citations=sum(binding.visibility == "confirmed" for binding in cited),
        resolved_citations=sum(
            binding.visibility == "confirmed" and binding.source_status == "resolved" for binding in cited
        ),
    )
    return GroundingReviewReport(
        run_id=records.manifest.run_id, ledger_version=records.manifest.grounding_schema_version,
        status=status, reason=reason, claims=rows, summary=summary,
    )
