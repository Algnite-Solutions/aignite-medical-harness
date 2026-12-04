import base64
from hashlib import sha256
from io import BytesIO
import json

from PIL import Image
from pydantic import ValidationError
import pytest

from ama.evidence.contracts import ImageAnnotation
from ama.evidence.records import ClaimEvent, EvidenceOrigin, EvidenceSource, GroundingInputError, GroundingRecords
from ama.evidence.review import GroundingQuery, GroundingReviewReport, review_grounding


def encode(value):
    return json.dumps(value).encode()


class SyntheticRun:
    """Build the on-disk run artifacts with content-addressed bytes."""

    def __init__(self, root, version):
        self.root = root
        self.version = version
        self.events = []
        self.directory = root / "grounding" / "blobs"
        self.directory.mkdir(parents=True)

    def blob(self, content):
        digest = sha256(content).hexdigest()
        (self.directory / digest).write_bytes(content)
        return digest

    def add(self, kind, *, agent_id="parent", episode_id="case", turn_id="t1", **details):
        seq = len(self.events) + 1
        event_id = f"evt_{seq}"
        self.events.append(dict(
            run_id="run-1", episode_id=episode_id, agent_id=agent_id, turn_id=turn_id,
            event_id=event_id, kind=kind, seq=seq, **details,
        ))
        return event_id

    def request(self, messages, releases, positions, *, protocol="chat_completions", status="received", **context):
        return self.add(
            "model_request", protocol=protocol, status=status,
            payload_sha256=self.blob(encode({"messages": messages})), releases=releases, positions=positions,
            **context,
        )

    def claim(self, request, evidence, *, stage="process", text="The tool reports a value.", **context):
        return self.add("claim", claim=text, evidence_ids=evidence, request_id=request, index=0, stage=stage, **context)

    def write(self):
        ledger = b"".join(encode(row) + b"\n" for row in self.events)
        (self.directory.parent / "events.jsonl").write_bytes(ledger)
        manifest = {"run_id": "run-1", "episode_ids": ["case", "other"]}
        if self.version is not None:
            manifest.update(grounding_schema_version=self.version, grounding_events_sha256=sha256(ledger).hexdigest())
        (self.root / "manifest.json").write_bytes(encode(manifest))


@pytest.mark.parametrize("version", [1, 2])
def test_both_ledger_versions_replay_claims_and_actual_received_evidence(tmp_path, version):
    run = SyntheticRun(tmp_path, version)
    body = "Lab value is 12."
    source = {"material_id": "tool:lab", "sha256": run.blob(body.encode()), "media": "text/plain",
              "selector": {"kind": "text", "start": 13, "end": 15, "quote": "12"}}
    releases = {}
    positions = {}
    messages = []
    for index, eid in enumerate(["lab:one", "lab:uncited"]):
        release_id = run.add("release", source=source, evidence_id=eid,
                             tool_call_id=f"call-{index}", message_sha256=source["sha256"])
        releases[eid] = [release_id]
        positions[release_id] = index
        messages.append({"role": "tool", "tool_call_id": f"call-{index}", "content": body})
    request = run.request(messages, releases, positions)
    claim = run.claim(request, ["lab:one", "lab:not_released"])
    if version == 2:
        claim_blob = run.blob(encode({"claim": run.events[-1]["claim"], "evidence_ids": run.events[-1]["evidence_ids"]}))
        claim_source = {**source, "material_id": f"claim:case:{claim}", "sha256": claim_blob,
                        "selector": {"kind": "claim"}, "claim_event_id": claim,
                        "derived_from": ["lab:one", "lab:not_released"]}
        release = run.add("release", evidence_id="claim:c1", source=claim_source,
                          tool_call_id="record", message_sha256=claim_blob)
        request = run.request(
            [{"role": "tool", "tool_call_id": "record", "content": (run.directory / claim_blob).read_text()}],
            {"claim:c1": [release]}, {release: 0},
        )
        run.claim(request, ["claim:c1"], stage="final", part="answer")
    run.write()

    result = GroundingQuery(GroundingRecords(tmp_path)).lookup("case", claim)
    report = review_grounding(tmp_path)
    assert [item.visibility for item in result.cited] == ["confirmed", "not_visible"]
    assert [item.evidence_id for item in result.received] == ["lab:one", "lab:uncited"]
    assert report.ledger_version == version and report.status == "complete"
    assert report.summary.resolved_citations == (2 if version == 2 else 1)
    assert GroundingReviewReport.model_validate_json(report.model_dump_json()) == report
    if version == 2:
        assert report.claims[-1].cited[0].claim_event_id == claim
    with pytest.raises(ValueError, match="requested episode"):
        GroundingQuery(GroundingRecords(tmp_path)).lookup("other", claim)


def test_table_adapter_and_image_crop_use_the_same_binding(tmp_path):
    run = SyntheticRun(tmp_path, 2)
    table = b"name,value\nexample,12\n"
    table_sha = run.blob(table)
    projected = b'{"value":12}'
    projected_sha = run.blob(projected)
    table_release = run.add(
        "release", evidence_id="lab:one", tool_call_id="lab", message_sha256=projected_sha,
        source={"material_id": "tool:projected", "sha256": projected_sha, "media": "application/json",
                "selector": {"kind": "json", "pointer": "/value"}},
    )
    image = Image.new("RGB", (10, 10))
    original, crop = BytesIO(), BytesIO()
    image.save(original, format="PNG")
    image.crop((2, 4, 5, 6)).save(crop, format="PNG")
    image_sha = run.blob(crop.getvalue())
    origin_sha = run.blob(original.getvalue())
    image_release = run.add(
        "release", evidence_id="image:crop", marker="Evidence: image:crop", image_digest=image_sha,
        source={"material_id": "image:example", "media": "image/png", "sha256": image_sha,
                "original_image_sha256": origin_sha,
                "selector": {"kind": "image", "size": [3, 2], "to_original": [1, 0, 2, 0, 1, 4]}},
    )
    url = "data:image/png;base64," + base64.b64encode(crop.getvalue()).decode()
    request = run.request(
        [{"role": "tool", "tool_call_id": "lab", "content": projected.decode()},
         {"role": "user", "content": [{"type": "text", "text": "Evidence: image:crop"},
                                    {"type": "image_url", "image_url": {"url": url}}]}],
        {"lab:one": [table_release], "image:crop": [image_release]}, {table_release: 0, image_release: 1},
    )
    run.claim(request, ["lab:one", "image:crop"])
    run.write()

    def map_table(source, read_blob):
        if source.material_id == "tool:projected":
            assert read_blob(source.sha256) == projected
            assert read_blob(table_sha).splitlines()[1].split(b",")[1] == b"12"
            return [EvidenceOrigin.model_validate({
                "material_id": "original:table", "sha256": table_sha,
                "selector": {"kind": "table", "row": 2, "column": 2},
            })]
        return []

    report = review_grounding(tmp_path, source_mapper=map_table)
    lab, image = report.claims[0].cited
    assert report.status == "complete"
    lab_origin, = lab.origins
    image_origin, = image.origins
    assert lab_origin.status == image_origin.status == "resolved"
    assert lab_origin.origin.selector.row == 2 and lab_origin.origin.selector.column == 2
    assert image_origin.origin.sha256 == origin_sha and image_origin.origin.selector.region == [2, 4, 5, 6]
    (run.directory / origin_sha).unlink()
    unavailable = review_grounding(tmp_path, source_mapper=map_table)
    image = unavailable.claims[0].cited[1]
    assert unavailable.status == "incomplete"
    assert image.source_status == "resolved" and image.origin_status == "unavailable"


@pytest.mark.parametrize("selector", [
    {"kind": "record", "pointer": "/value"},
    {"kind": "pdf_text", "page": 1},
    {"kind": "pdf_ocr", "page": 1},
    {"kind": "pdf_table", "page": 1},
    {"kind": "table", "row": 2, "column": 1, "sheet": "A"},
])
def test_unsupported_selector_preserves_replay_and_still_checks_blob_integrity(tmp_path, selector):
    run = SyntheticRun(tmp_path, 2)
    body = b"tool result"
    digest = run.blob(body)
    origin_bytes = b"original snapshot"
    origin = EvidenceOrigin(material_id="original", sha256=run.blob(origin_bytes), selector=selector)
    release = run.add(
        "release", evidence_id="tool:e1", tool_call_id="call", message_sha256=digest,
        source={"material_id": "tool", "sha256": digest, "media": "text/plain",
                "selector": selector, "origin": origin.model_dump(exclude_none=True)},
    )
    request = run.request(
        [{"role": "tool", "tool_call_id": "call", "content": body.decode()}],
        {"tool:e1": [release]}, {release: 0},
    )
    run.claim(request, ["tool:e1"])
    run.write()
    report = review_grounding(tmp_path)
    binding, = report.claims[0].cited
    assert (report.status, report.reason) == ("complete", None)
    assert binding.visibility == "confirmed"
    assert binding.source_status == binding.origin_status == "unsupported"
    assert [(item.origin, item.status) for item in binding.origins] == [(origin, "unsupported")]
    assert report.summary.confirmed_citations == 1
    assert report.summary.resolved_citations == 0

    def map_original(_source, read_blob):
        assert read_blob(origin.sha256) == origin_bytes
        return [origin]

    mapped, = review_grounding(tmp_path, source_mapper=map_original).claims[0].cited
    assert mapped.origin_status == "resolved"
    assert mapped.source_status == "unsupported"
    assert [(item.origin, item.status) for item in mapped.origins] == [(origin, "resolved")]

    (run.directory / origin.sha256).unlink()
    incomplete = review_grounding(tmp_path)
    assert (incomplete.status, incomplete.reason) == ("incomplete", "evidence_unavailable")
    binding, = incomplete.claims[0].cited
    assert binding.origin_status == "unavailable"
    assert [(item.origin, item.status) for item in binding.origins] == [(origin, "unavailable")]

    (run.directory / digest).write_bytes(b"tampered")
    incomplete = review_grounding(tmp_path)
    assert (incomplete.status, incomplete.reason) == ("incomplete", "evidence_unavailable")
    binding, = incomplete.claims[0].cited
    assert binding.source_status == "invalid"
    assert [(item.origin, item.status) for item in binding.origins] == [(origin, "unavailable")]


def test_legacy_origin_is_validated_and_migrated_to_origins():
    origin = {"material_id": "original", "sha256": "a" * 64, "selector": {"kind": "whole"}}
    source = {**origin, "material_id": "snapshot", "media": "text/plain"}
    migrated = EvidenceSource.model_validate({**source, "origin": origin, "adapter_tag": "kept"})
    assert migrated.origins == [EvidenceOrigin.model_validate(origin)]
    assert migrated.model_extra == {"adapter_tag": "kept"}
    assert "origin" not in migrated.model_dump()
    assert EvidenceSource.model_validate({**source, "origin": None}).origins == []
    with pytest.raises(ValidationError, match="either origin or origins"):
        EvidenceSource.model_validate({**source, "origin": origin, "origins": [origin]})
    with pytest.raises(ValidationError, match="origins.0.sha256"):
        EvidenceSource.model_validate({**source, "origin": {**origin, "sha256": "invalid"}})


@pytest.mark.parametrize(("fault", "origin_status"), [
    (None, "unsupported"),
    ("row", "unavailable"),
    ("column", "unavailable"),
    ("missing", "unavailable"),
    ("corrupt", "unavailable"),
])
def test_each_origin_has_its_own_status_and_csv_whole_row_is_supported(tmp_path, fault, origin_status):
    run = SyntheticRun(tmp_path, 2)
    body = b'{"results":[{"value":"12"},{"value":"36"}]}'
    digest = run.blob(body)
    table_sha = run.blob(b"name,value\nexample,12\n\nexample,36\n")
    workbook_sha = run.blob(b"opaque workbook")
    origins = [
        {"material_id": "labs", "sha256": table_sha, "selector": {"kind": "table", "row": 2, "column": 2}},
        {"material_id": "labs", "sha256": table_sha, "selector": {"kind": "table", "row": 4, "column": None}},
        {"material_id": "labs", "sha256": table_sha, "selector": {"kind": "table", "row": 3}},
        {"material_id": "workbook", "sha256": workbook_sha, "selector": {"kind": "table", "row": 4, "sheet": "A"}},
    ]
    if fault in {"row", "column"}:
        selector = {"kind": "table", "row": 5} if fault == "row" else {"kind": "table", "row": 4, "column": 3}
        origins.append({"material_id": "labs", "sha256": table_sha, "selector": selector})
    if fault == "missing":
        (run.directory / workbook_sha).unlink()
    if fault == "corrupt":
        (run.directory / workbook_sha).write_bytes(b"tampered")
    release = run.add(
        "release", evidence_id="lab:all", tool_call_id="labs", message_sha256=digest,
        source={"material_id": "tool:lab", "sha256": digest, "media": "application/json",
                "selector": {"kind": "json", "pointer": "/results"}, "origins": origins},
    )
    request = run.request(
        [{"role": "tool", "tool_call_id": "labs", "content": body.decode()}],
        {"lab:all": [release]}, {release: 0},
    )
    run.claim(request, ["lab:all"])
    run.write()
    report = review_grounding(tmp_path, source_mapper=lambda _source, _read_blob: [])
    binding, = report.claims[0].cited
    assert binding.source_status == "resolved"
    assert [item.origin for item in binding.origins] == [EvidenceOrigin.model_validate(origin) for origin in origins]
    expected = ["resolved", "resolved", "resolved", "unsupported"]
    if fault in {"row", "column"}:
        expected.append("unavailable")
    elif fault in {"missing", "corrupt"}:
        expected[-1] = "unavailable"
    assert [item.status for item in binding.origins] == expected
    assert binding.origin_status == origin_status
    assert (report.status, report.reason) == (
        ("complete", None) if fault is None else ("incomplete", "evidence_unavailable")
    )


@pytest.mark.parametrize("fault", ["missing", "corrupt", "mapper_error"])
def test_mapper_locations_are_digest_checked_without_discarding_embedded_origins(tmp_path, fault):
    run = SyntheticRun(tmp_path, 2)
    digest = run.blob(b"snapshot")
    embedded = EvidenceOrigin(material_id="inline", sha256=digest, selector={"kind": "whole"})
    valid = EvidenceOrigin(material_id="mapped", sha256=digest, selector={"kind": "pdf_ocr", "page": 1})
    bad_sha = run.blob(b"bad location")
    invalid = EvidenceOrigin(material_id="unavailable", sha256=bad_sha, selector={"kind": "whole"})
    if fault == "missing":
        (run.directory / bad_sha).unlink()
    if fault == "corrupt":
        (run.directory / bad_sha).write_bytes(b"tampered")
    release = run.add(
        "release", evidence_id="e:1", tool_call_id="call", message_sha256=digest,
        source={"material_id": "tool", "sha256": digest, "media": "text/plain",
                "selector": {"kind": "whole"}, "origins": [embedded.model_dump()]},
    )
    request = run.request(
        [{"role": "tool", "tool_call_id": "call", "content": "snapshot"}], {"e:1": [release]}, {release: 0},
    )
    run.claim(request, ["e:1"])
    run.write()

    def mapper(_source, read_blob):
        assert read_blob(digest) == b"snapshot"
        if fault == "mapper_error":
            raise ValueError("the adapter rejected its projection")
        return [valid, invalid]

    report = review_grounding(tmp_path, source_mapper=mapper)
    binding, = report.claims[0].cited
    expected = [(embedded, "resolved")]
    if fault != "mapper_error":
        expected = [(valid, "resolved"), (invalid, "unavailable"), *expected]
    assert [(item.origin, item.status) for item in binding.origins] == expected
    assert binding.origin_status == "unavailable"
    assert (report.status, report.reason) == ("incomplete", "evidence_unavailable")


@pytest.mark.parametrize(("other_evidence", "associated_id"), [
    ([], "image:0"),
    (["image:1"], None),
    (["image:unknown"], None),
])
def test_legacy_floating_boxes_are_preserved_with_explicit_image_association(tmp_path, other_evidence, associated_id):
    run = SyntheticRun(tmp_path, 2)
    image = BytesIO()
    Image.new("RGB", (10, 10)).save(image, format="PNG")
    png = image.getvalue()
    digest = run.blob(png)
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    releases, positions, messages = {}, {}, []
    for i in range(2):
        eid = f"image:{i}"
        marker = f"Evidence: {eid}"
        release = run.add(
            "release", evidence_id=eid, marker=marker, image_digest=digest,
            source={"material_id": eid, "sha256": digest, "media": "image/png",
                    "selector": {"kind": "image", "size": [10, 10]}},
        )
        releases[eid] = [release]
        positions[release] = i
        messages.append({"content": [{"text": marker}, {"image_url": {"url": url}}]})
    request = run.request(messages, releases, positions)
    legacy = [0.25, 1.75, 8.25, 9.5]
    annotation = {"evidence_id": "image:0", "region": {"left": 0, "top": 1, "right": 8, "bottom": 9}}
    claim_id = run.claim(request, ["image:0", *other_evidence], stage="final", part="reasoning",
                         boxes=[legacy, annotation], extensions={"slake/task": {"type": "localization"}})
    run.write()
    report = review_grounding(tmp_path)
    row, = report.claims
    assert row.claim.event_id == claim_id
    assert row.claim.boxes == [legacy, ImageAnnotation.model_validate(annotation)]
    assert row.claim.extensions == {"slake/task": {"type": "localization"}}
    assert "boxes" not in row.claim.model_extra and "extensions" not in row.claim.model_extra
    assert row.legacy_box_image.status == ("associated" if associated_id else "unconfirmed")
    assert row.legacy_box_image.evidence_id == associated_id
    assert GroundingReviewReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize("fields", [
    {"boxes": [[1.2, 2.3, 4.5]]},
    {"boxes": [[1.2, 2.3, 4.5, float("inf")]]},
    {"boxes": [[True, 2.3, 4.5, 5.6]]},
    {"boxes": [{"evidence_id": "image:other", "region": {"left": 0, "top": 1, "right": 8, "bottom": 9}}]},
    {"boxes": [{"evidence_id": "image:0", "region": {"left": 4, "top": 1, "right": 4, "bottom": 9}}]},
    {"extensions": ["invalid"]},
])
def test_claim_event_validates_boxes_and_extensions(tmp_path, fields):
    run = SyntheticRun(tmp_path, 2)
    run.claim(None, ["image:0"], **fields)
    with pytest.raises(ValidationError):
        ClaimEvent.model_validate(run.events[0])


def test_submission_attempt_remains_queryable_and_is_excluded_from_review(tmp_path):
    run = SyntheticRun(tmp_path, 2)
    attempt = run.claim(None, ["missing:e1"], stage="submission_attempt")
    run.write()

    result = GroundingQuery(GroundingRecords(tmp_path)).lookup("case", attempt)
    assert (result.claim.stage, result.request_status) == ("submission_attempt", "unavailable")
    report = review_grounding(tmp_path)
    assert report.status == "complete"
    assert report.summary.claims == 0


@pytest.mark.parametrize(("version", "fault", "status", "reason"), [
    (None, None, "not_recorded", "not_recorded"),
    (3, None, "incomplete", "unsupported_schema"),
    (2, "events", "incomplete", "missing_events"),
    (2, "modified-ledger", "incomplete", "invalid_events"),
    (2, "request", "incomplete", "request_unavailable"),
    (2, "wire-content", "incomplete", "evidence_unavailable"),
    (2, "source", "incomplete", "evidence_unavailable"),
])
def test_replay_reports_unavailable_run_files_and_mismatched_content(tmp_path, version, fault, status, reason):
    run = SyntheticRun(tmp_path, version)
    body = "value"
    digest = run.blob(body.encode())
    release = run.add(
        "release", evidence_id="e:a", tool_call_id="call", message_sha256=digest,
        source={"material_id": "m", "sha256": digest, "media": "text/plain", "selector": {"kind": "whole"}},
    )
    request = run.request(
        [{"role": "tool", "tool_call_id": "call", "content": "wrong" if fault == "wire-content" else body}],
        {"e:a": [release]}, {release: 0},
    )
    run.claim(request, ["e:a"])
    run.write()
    ledger = run.directory.parent / "events.jsonl"
    if fault == "events":
        ledger.unlink()
    if fault == "modified-ledger":
        ledger.write_bytes(ledger.read_bytes().replace(b"t1", b"t2"))
    if fault == "request":
        (run.directory / run.events[1]["payload_sha256"]).unlink()
    if fault == "source":
        (run.directory / digest).write_bytes(b"tampered")
    result = review_grounding(tmp_path)
    assert (result.status, result.reason) == (status, reason)
    if fault == "wire-content":
        assert result.claims[0].received == []
        assert result.claims[0].cited[0].visibility == "unconfirmed"
    if fault == "source":
        assert result.claims[0].cited[0].source_status == "invalid"


def test_manifest_is_required(tmp_path):
    with pytest.raises(GroundingInputError, match="manifest"):
        review_grounding(tmp_path)


def test_later_turn_can_recite_received_evidence_but_cannot_borrow_another_agents_release(tmp_path):
    run = SyntheticRun(tmp_path, 2)
    body = b"recorded evidence"
    digest = run.blob(body)
    source = {"material_id": "m", "sha256": digest, "media": "text/plain", "selector": {"kind": "whole"}}
    old = run.add("release", evidence_id="exam:e1", source=source, tool_call_id="call", message_sha256=digest)
    other = run.add("release", agent_id="other-agent", evidence_id="exam:e2", source=source,
                    tool_call_id="call", message_sha256=digest)
    request = run.request([{"role": "tool", "tool_call_id": "call", "content": body.decode()}],
                          {"exam:e1": [old], "exam:e2": [other]}, {old: 0, other: 0}, turn_id="t2")
    run.claim(request, ["exam:e1", "exam:e2"], turn_id="t2")
    run.write()

    row, = review_grounding(tmp_path).claims
    assert [entry.visibility for entry in row.cited] == ["confirmed", "unconfirmed"]
    assert row.unconfirmed_received_ids == ["exam:e2"]


def test_invalid_final_claim_event_is_reported_as_incomplete(tmp_path):
    run = SyntheticRun(tmp_path, 2)
    run.add("invalid_claims", stage="final", request_id=None)
    run.write()

    report = review_grounding(tmp_path)
    assert (report.status, report.reason, report.summary.claims) == ("incomplete", "invalid_final_claims", 0)


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("protocol", ["chat_completions", "logical"])
def test_handoff_links_only_sealed_child_claims_in_the_same_job(tmp_path, version, protocol):
    run = SyntheticRun(tmp_path, version)
    delegation = run.add("delegation", job_id="job-1", tool_call_id="delegate")
    child_request = run.request([], {}, {}, agent_id="job-1")
    child = run.claim(child_request, [], stage="sealed", agent_id="job-1")
    other_request = run.request([], {}, {}, agent_id="job-1", episode_id="other")
    run.claim(other_request, [], stage="sealed", agent_id="job-1", episode_id="other")
    submission = run.blob(b'{"findings":"sealed"}')
    body = "Here are the sealed findings."
    response = run.blob(body.encode())
    handoff = run.add("handoff", job_id="job-1", delegation_id=delegation, tool_call_id="delegate",
                      evidence_ids=["research:job-1:result"], response_sha256=response, submission_sha256=submission)
    release = run.add(
        "release", evidence_id="research:job-1:result", handoff_id=handoff,
        tool_call_id="delegate", message_sha256=response,
        source={"material_id": "result", "sha256": response, "media": "text/plain", "selector": {"kind": "whole"}},
    )
    request = run.request(
        [{"role": "tool", "tool_call_id": "delegate", "content": body}],
        {"research:job-1:result": [release]}, {release: 0}, protocol=protocol,
    )
    parent = run.claim(request, ["research:job-1:result"])
    run.write()
    result = GroundingQuery(GroundingRecords(tmp_path)).lookup("case", parent)
    binding, = result.cited
    assert result.received == [binding]
    assert binding.handoff_status == "verified"
    assert binding.handoff_id == handoff and binding.child_claim_ids == [child]
    assert binding.source_status == "resolved"
    assert binding.source.sha256 == response
    report = review_grounding(tmp_path)
    if protocol == "logical":
        assert result.request_status == "logical"
        assert binding.visibility == "unconfirmed"
        assert result.unconfirmed_received_ids == ["research:job-1:result"]
        assert report.summary.confirmed_citations == report.summary.resolved_citations == 0
        assert (report.status, report.reason) == ("incomplete", "request_logical")
    else:
        assert result.request_status == "verified"
        assert binding.visibility == "confirmed"
        assert result.unconfirmed_received_ids == []
        assert report.summary.confirmed_citations == report.summary.resolved_citations == 1
        assert (report.status, report.reason) == ("complete", None)
    (run.directory / submission).unlink()
    binding = GroundingQuery(GroundingRecords(tmp_path)).lookup("case", parent).cited[0]
    assert binding.handoff_status == "missing" and binding.child_claim_ids == []


@pytest.mark.parametrize("status", ["received", "delivery_unknown"])
def test_logical_request_never_confirms_cited_or_uncited_evidence(tmp_path, status):
    run = SyntheticRun(tmp_path, 2)
    body = b"lab value"
    digest = run.blob(body)
    release = run.add(
        "release", evidence_id="lab:uncited", tool_call_id="lab", message_sha256=digest,
        source={"material_id": "tool", "sha256": digest, "media": "text/plain",
                "selector": {"kind": "whole"},
                "origins": [{"material_id": "origin", "sha256": digest, "selector": {"kind": "whole"}}]},
    )
    request = run.request(
        [{"role": "tool", "tool_call_id": "lab", "content": body.decode()}],
        {"lab:uncited": [release]}, {release: 0}, protocol="logical", status=status,
    )
    run.claim(request, ["lab:not_released"])
    run.write()
    report = review_grounding(tmp_path)
    result, = report.claims
    assert result.request_status == "logical"
    assert result.cited[0].visibility == "unconfirmed"
    binding, = result.received
    assert binding.visibility == "unconfirmed" and binding.origin_status == "resolved"
    assert binding.release_ids == [release] and result.unconfirmed_received_ids == ["lab:uncited"]
    assert (report.status, report.reason) == ("incomplete", "request_logical")


def test_logical_request_without_any_evidence_is_still_incomplete(tmp_path):
    run = SyntheticRun(tmp_path, 2)
    run.claim(run.request([], {}, {}, protocol="logical"), [])
    run.write()
    report = review_grounding(tmp_path)
    assert report.claims[0].request_status == "logical"
    assert (report.status, report.reason) == ("incomplete", "request_logical")
