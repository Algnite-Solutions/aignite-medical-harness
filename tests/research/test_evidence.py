from hashlib import sha256
import json
import os
import subprocess
import sys

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from ama.evidence.lookup import Resolver
from ama.evidence.sources import pointer_get
from ama.runner import execute
from tests.research.test_research import SyntheticRuntime, config, dataset
from tests.support.fakes import FakeModel, call, calls


class EvidenceRuntime(SyntheticRuntime):
    """Use the same job lifecycle, with only the sandbox execution mocked."""

    def execute_python(self, program, arguments):
        self.commands += 1
        path = self.root / "input" / f"frozen-{self.commands}.py"
        path.write_bytes(program)
        args = [str(self.root / "input" / item[7:]) if item.startswith("/input/") else item
                for item in arguments]
        proc = subprocess.run([sys.executable, "-P", str(path), *args], cwd=self.work,
                              capture_output=True, timeout=15, check=False)
        return {"exit_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
                "command": ["python3", "-I", str(path), *arguments], "image_id": "synthetic-test"}

    def write(self, path, text):
        (self.work / path).write_text(text, encoding="utf-8")
        return {"written": True}


def portable_fixture_io(monkeypatch):
    if os.name != "nt":
        return
    from ama.evidence import research_tools
    from ama.research import context, session

    def read(root, name, *, limit, source_limit=5 * 1024**2, offset=0):
        raw = (root / name).read_bytes()
        assert len(raw) <= source_limit
        return raw[offset:offset + limit], len(raw)

    def write(root, name, data):
        (root / name).write_bytes(data)

    def stage(source, destination, *, max_bytes, check_deadline):
        check_deadline()
        raw = source.read_bytes()
        assert len(raw) <= max_bytes
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(raw)
        return sha256(raw).hexdigest(), len(raw)

    monkeypatch.setattr(session, "read_bytes", read)
    monkeypatch.setattr(research_tools, "read_bytes", read)
    monkeypatch.setattr(context, "write_bytes", write)
    monkeypatch.setattr(context, "stage_file", stage)


def make_pdf(path):
    writer = PdfWriter()
    for page_name in ("First page", "Second page"):
        page = writer.add_blank_page(300, 200)
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                })
            })
        })
        stream = DecodedStreamObject()
        stream.set_data(
            f"BT /F1 12 Tf 20 130 Td ({page_name}. The study included 20 records.) Tj ET".encode()
        )
        page.replace_contents(stream)
    writer.write(path)


def tool(name, args, identifier):
    return call(name, json.dumps(args), identifier)


class GroundedChild(FakeModel):
    def __init__(self, pdf, reads=False):
        super().__init__()
        self.pdf = pdf
        self.reads = reads

    def complete(self, history, tools=None):
        step = len(self.requests)
        self.requests.append(history.copy())
        if self.pdf and step in (0, 1):
            return calls(tool("research_read_pdf", {"path": "/input/cohort/paper.pdf", "page": step + 1}, f"page{step}"))
        if self.reads and step == 0:
            if self.reads == "context":
                return calls(tool("research_read_fields", {"path": "/input/context.json",
                                 "fields": [{"pointer": "/released/0/evidence/0/text"}]}, "read-context"))
            return calls(tool("research_read_fields", {"path": "/input/cohort/values.jsonl",
                             "fields": [{"row": 2, "pointer": "/amount"}]}, "read-cell"))
        if not self.pdf and not self.reads and step == 0:
            code = ("import json, sys\nfrom pathlib import Path\n"
                    "values = json.loads(Path(sys.argv[1]).read_text())\n"
                    "print(json.dumps({'estimate': {'value': sum(values) / len(values)}}))\n")
            return calls(tool("sandbox_write_file", {"path": "analysis.py", "text": code}, "write-code"))
        if not self.pdf and not self.reads and step == 1:
            return calls(tool("sandbox_exec", {"program": "analysis.py", "inputs": ["/input/cohort/values.json"],
                                               "pointers": ["/estimate/value"]}, "execute"))
        if step == (1 if self.reads else 2):
            result = json.loads(history[-1]["content"])["result"]
            self.selected_id = (result["sentences"][-1] if self.pdf else result["fields"][0])["evidence_id"]
            value = 20 if self.pdf else result["fields"][0]["value"]
            submission = {"findings": {"value": value}, "method": "Synthetic fixture",
                          "limitations": ["Synthetic data"], "artifacts": [],
                          "claims": [{"claim": "Observed result", "evidence_ids": [self.selected_id]}]}
            return calls(tool("sandbox_write_file", {"path": "result.json", "text": json.dumps(submission)}, "write-sub"))
        return calls(tool("research_submit", {"path": "result.json"}, "submit"))


class GroundedParent(FakeModel):
    def complete(self, history, tools=None):
        messages = [msg for msg in history if msg.get("tool_call_id") == "delegate"]
        if not messages:
            return calls(tool("research_run", {"question": "Inspect the staged evidence."}, "delegate"))
        delivered = json.loads(messages[-1]["content"].split("\nCiteable evidence IDs: ")[0])
        value = delivered["result"]["findings"]["value"]
        eid = delivered["result"]["claims"][0]["evidence_ids"][0]
        return {"role": "assistant", "content": json.dumps(
            {"answer": {"value": value}, "reasoning_summary": "Result from the delegated analysis.",
             "claims": [{"claim": f"The result was {value}.", "evidence_ids": [eid]},
                        {"claim": "The original evidence was presented.", "evidence_ids": ["values"]}]})}


@pytest.mark.parametrize(("pdf", "reads"), [(True, False), (False, False), (False, True), (False, "context")])
def test_delegated_evidence_lookup(tmp_path, monkeypatch, pdf, reads):
    from ama.research import session

    portable_fixture_io(monkeypatch)
    child = GroundedChild(pdf, reads)
    monkeypatch.setattr(session, "DockerRuntime", EvidenceRuntime)
    monkeypatch.setattr(session.Model, "from_config", lambda *_args, **_kwargs: child)
    fixture = tmp_path / ("paper.pdf" if pdf else "values.jsonl" if reads else "values.json")
    if pdf:
        make_pdf(fixture)
    elif reads:
        fixture.write_bytes(b'{"amount":0.48}\n{"amount":0.16}\n')
    else:
        fixture.write_text("[0.16, 0.48]", encoding="utf-8")
    digest = sha256(fixture.read_bytes()).hexdigest()
    settings = {"name": fixture.name, "path": fixture, "sha256": digest}
    if not pdf and reads != "context":
        original = tmp_path / "original.csv"
        original.write_bytes(b"id,amount\nother,0.48\nwanted,0.16\n")
        mapping = {"schema": "ama-input-origins-v1", "input_sha256": digest,
                   "format": "jsonl" if reads else "json",
                   "materials": {"o": {"file": "original.csv", "sha256": sha256(original.read_bytes()).hexdigest(),
                                        "kind": "csv", "header_row": 1, "id_column": "id",
                                        "columns": {"id": 1, "amount": 2}}},
                   "tables": [{"prefix": "", "material": "o",
                               "rows": {"2" if reads else "": {"number": 3, "key": "wanted"}},
                               "columns": {"amount" if reads else "0": ["amount"]}}]}
        path = tmp_path / "map.json"
        path.write_bytes(json.dumps(mapping).encode())
        settings["origins"] = {"path": path, "sha256": sha256(path.read_bytes()).hexdigest()}
    options = config(inputs=[settings])
    ds = dataset(tmp_path / "dataset")
    episodes = ds / "episodes.jsonl"
    case = json.loads(episodes.read_bytes())
    case["turns"] = case["turns"][:1]
    episodes.write_text(json.dumps(case) + "\n", encoding="utf-8")
    run = execute(ds, GroundedParent(), research_config=options, grounding=True, runs_root=tmp_path / "runs")
    resolver = Resolver(run, source_root=tmp_path)
    final = [claim for claim in resolver.claims("case")["claims"] if claim["stage"] == "final"]
    assert len(final) == 2, (run / "diagnostics.jsonl").read_text()
    primary = resolver.lookup("case", final[0]["claim_id"])["references"][0]
    assert primary["visibility"] == "visible"
    assert primary["handoff"]["status"] == "handoff"
    assert len(primary["handoff"]["child_claim_ids"]) == 1
    assert primary["source"]["status"] == "resolved"
    direct = resolver.lookup("case", final[1]["claim_id"])["references"][0]
    assert direct["handoff"]["status"] == "direct"
    if pdf:
        assert primary["source"]["selector"]["page"] == 2
        assert primary["source"]["pdf_sha256"] == digest
        assert primary["source"]["value"] == "The study included 20 records."
    elif reads == "context":
        assert primary["source"]["value"] == "[2,4,6]"
        upstream = primary["source"]["upstream"]
        assert upstream["status"] == "resolved"
        assert upstream["scope"] == "recorded_observation"
        parent_release, = upstream["sources"]
        assert parent_release["value"] == "[2,4,6]"
        assert parent_release["evidence_id"] == "values"
        assert resolver.events[parent_release["release_id"]]["agent_id"] == "parent"
    elif reads:
        assert primary["source"]["access"] == "structured_read"
        assert primary["source"]["value"] == 0.16
        assert primary["source"]["selector"] == {"kind": "jsonl", "row": 2, "pointer": "/amount"}
        origin = primary["source"]["upstream"]
    else:
        assert primary["source"]["value"] == 0.32
        assert primary["source"]["selector"]["pointer"] == "/estimate/value"
        proof = primary["source"]["derivation"]
        assert proof["status"] == "verified"
        assert "sum(values)" in proof["code"]
        assert proof["inputs"] == [{"path": "/input/cohort/values.json", "sha256": digest,
                                   "origins_sha256": settings["origins"]["sha256"]}]
        assert proof["field_read_status"] == "unknown"
        assert proof["input_origins"]["/input/cohort/values.json"]["status"] == "recorded"
        checked = resolver.lookup("case", final[0]["claim_id"], child.selected_id,
                                  input_location=("/input/cohort/values.json", "/0", None))
        origin = checked["references"][0]["source"]["derivation"]["input_location"]
    if not pdf and reads != "context":
        assert origin["status"] == "resolved"
        cell, = origin["sources"]
        assert (cell["file"], cell["row"], cell["column"], cell["column_name"], cell["value"]) == (
            "original.csv", 3, 2, "amount", "0.16"
        )
    row = json.loads((run / "decisions.jsonl").read_bytes())
    assert row["output_validation"]["citations"] == "valid"
    assert row["decision"]["citations"] == [child.selected_id, "values"]
    blob = run / "grounding" / "blobs" / primary["source"]["sha256"]
    original = blob.read_bytes()
    try:
        blob.write_bytes(b"changed after the run")
        replayed = resolver.lookup("case", final[0]["claim_id"])["references"][0]
        assert replayed["handoff"]["status"] == "handoff"
        assert replayed["source"]["status"] == "version_mismatch"
    finally:
        blob.write_bytes(original)


def test_pointer_requires_an_exact_location():
    assert pointer_get({"field/name": [{"~": 1}]}, "/field~1name/0/~0") == 1
    with pytest.raises(ValueError):
        pointer_get([1], "/00")


def test_input_origin_can_reuse_an_exact_text_selector(tmp_path):
    from ama.evidence.origins import locate_origins
    from ama.evidence.sources import BlobStore

    store = BlobStore(tmp_path / "grounding")
    original = tmp_path / "article.txt"
    original.write_bytes(b"First. Twenty records. Last.")
    raw_hash = sha256(original.read_bytes()).hexdigest()
    digest = store.put(b'{"excerpt":"Twenty records."}')
    source = {"material_id": "article", "sha256": raw_hash, "media": "text/plain",
              "selector": {"kind": "text", "start": 7, "end": 22,
                           "quote": "Twenty records.", "prefix": "First. ", "suffix": " Last."}}
    mapping = {"schema": "ama-input-origins-v1", "input_sha256": digest, "format": "json",
               "materials": {"article": {"file": "article.txt", "sha256": raw_hash, "kind": "text"}},
               "links": [{"pointer": "/excerpt", "source": source}]}
    entry = {"sha256": digest, "origins_sha256": store.json(mapping)}
    assert locate_origins(store, entry, "/excerpt")["status"] == "source_root_required"
    resolved = locate_origins(store, entry, "/excerpt", source_root=tmp_path)
    assert resolved["status"] == "resolved"
    assert resolved["sources"][0]["value"] == "Twenty records."
    original.write_bytes(b"Different source version")
    assert locate_origins(store, entry, "/excerpt", source_root=tmp_path)["status"] == "version_mismatch"


def test_image_region_maps_back_to_the_verified_original(tmp_path):
    from io import BytesIO

    from PIL import Image

    from ama.evidence.sources import BlobStore, material, resolve_source

    def png(size):
        output = BytesIO()
        Image.new("RGB", size).save(output, format="PNG")
        return output.getvalue()

    store = BlobStore(tmp_path)
    original = store.put(png((20, 30)))
    source = material(store, png((5, 10)), identity="crop", media="image/png",
                      selector={"kind": "image", "size": [5, 10], "region": [1, 2, 4, 8],
                                "to_original": [-1, 0, 10, 0, 1, 4]},
                      original_image_sha256=original)
    result = resolve_source(store, source)
    assert result["status"] == "resolved"
    assert result["value"]["original_region"] == [6, 6, 9, 12]
    source["selector"]["region"] = [1, 2, 8, 12]
    assert resolve_source(store, source)["status"] == "selector_mismatch"


def test_medagentbench_coverage_is_disjoint_and_stratified():
    from collections import Counter

    from scripts.medagentbench_grounding import SMOKE_IDS, coverage_ids

    test = [f"task{task}_{number}" for task in range(1, 11) for number in range(30, 0, -1)]
    coverage = coverage_ids(test)
    assert len(coverage) == 20
    assert not set(coverage).intersection(SMOKE_IDS)
    assert Counter(item.partition("_")[0] for item in coverage) == {
        f"task{task}": 2 for task in range(1, 11)
    }
    assert coverage[:2] == ["task1_30", "task1_29"]


@pytest.mark.parametrize("gap", [None, "not_executed", "missing_decision", "missing_terminal_state"])
def test_medagentbench_coverage_requires_execution_of_every_locked_episode(tmp_path, monkeypatch, gap):
    from scripts import medagentbench_grounding as med

    class RecordedChains:
        def __init__(self, run):
            self.episodes = set(episodes)

        def claims(self, episode):
            rows = [{"agent_id": "parent", "stage": "final", "claim_id": "claim"}] if episode in complete else []
            return {"status": "recorded", "claims": rows}

        def lookup(self, episode, claim):
            return {"references": [{"evidence_id": "ev_result", "visibility": "visible",
                                    "handoff": {"status": "handoff"},
                                    "source": {"status": "resolved", "derivation": {"status": "verified"}}}]}

    episodes = [f"task{task}_{number}" for task in range(1, 11) for number in range(30, 0, -1)]
    episodes = med.coverage_ids(episodes)
    complete = episodes[::2]
    bystanders = episodes[1::2]
    decisions = []
    for episode in episodes:
        if gap == "missing_decision" and episode in bystanders:
            continue
        state = ("not_executed" if gap == "not_executed" and episode in bystanders
                 else "running" if gap == "missing_terminal_state" and episode in bystanders else "completed")
        decisions.append({"episode_id": episode, "turn_id": "t1", "termination": state,
                          "model_calls": 0 if state == "not_executed" else 1})
    run = tmp_path / "run"
    run.mkdir()
    group = tmp_path / "coverage"
    group.mkdir()
    med.write_json(run / "manifest.json", {"episode_ids": episodes,
                                         "expected_turns": {episode: ["t1"] for episode in episodes}})
    (run / "decisions.jsonl").write_bytes(b"".join(json.dumps(row).encode() + b"\n" for row in decisions))
    med.write_json(tmp_path / "acceptance-lock.json", {"coverage": episodes})
    med.write_json(group / "run.json", {"run": str(run)})
    monkeypatch.setattr(med, "Resolver", RecordedChains)
    monkeypatch.setenv("GROUNDING_BATCH_DIR", str(tmp_path))
    status = med.main("grounding-audit", ["coverage"], None, None,
                      lambda _: {"aggregate": {}, "termination_counts": {}})
    summary = json.loads((group / "grounding-summary.json").read_bytes())
    assert status == int(gap is not None)
    assert summary["coverage_passed"] is (gap is None)
    assert summary["total"] == 20
    assert summary["complete"] == 10
    assert summary["execution_gaps"] == (
        [{"episode_id": episode, "reason": gap} for episode in bystanders] if gap else []
    )


@pytest.mark.parametrize("staged", [(0,), (0, 1)])
def test_child_context_citation_uses_only_staged_release_events(tmp_path, staged):
    from types import SimpleNamespace

    from ama.evidence.ledger import EvidenceLog
    from ama.evidence.sources import material
    from ama.research.context import ResearchContextProvider
    from ama.research.session import ResearchSession
    from ama.tools import ToolResult

    (tmp_path / "manifest.json").write_text(json.dumps(
        {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 1}
    ))
    log = EvidenceLog(tmp_path, "test")
    parent = log.lane("case", "parent", "t1")
    child = log.lane("case", "child", "t1")
    provider = ResearchContextProvider("case", tmp_path, ())
    eid = "reused-evidence"
    snapshots = ["First material version", "Second material version"]
    for i, snapshot in enumerate(snapshots):
        source = material(log.store, snapshot.encode(), identity=eid, selector={"kind": "whole"})
        result = ToolResult(snapshot, evidence_ids=[eid], evidence_sources={eid: source})
        # A provider may reuse a call ID. Recorder event IDs still distinguish the results.
        event_id = parent.event("tool_request", tool_call_id="repeat")
        if i in staged:
            provider.diagnostic_result("read_record", result, request_id=event_id)
        parent.tool_result("read_record", "repeat", "ok", json.dumps([snapshot, eid]), result, i)

    context = json.dumps({"released": provider.released})
    session = SimpleNamespace(evidence=child, parent_evidence=parent,
                              bundle={"files": {"context.json": sha256(context.encode()).hexdigest()}},
                              runtime=SimpleNamespace(read=lambda *a, **kw: {"text": context, "truncated": False}))
    result = ResearchSession.read(session, "/input/context.json")
    assert isinstance(result, ToolResult)
    text = result.text + "\nCiteable evidence IDs: " + json.dumps(result.evidence_ids)
    child.tool_result("sandbox_read_file", "context-read", "ok", text, result, 0)
    child.request([{"role": "tool", "tool_call_id": "context-read", "content": text}], [], [], 1, None)
    child.claims([{"claim": "Based on the received context", "evidence_ids": [eid]}], stage="sealed")
    resolver = Resolver(tmp_path)
    claim, = resolver.claims("case")["claims"]
    ref, = resolver.lookup("case", claim["claim_id"])["references"]
    assert ref["visibility"] == "visible"
    assert len(ref["release_ids"]) == len(staged)
    releases = [resolver.events[event] for event in ref["release_ids"]]
    expected_ids = [event for event, *_ in parent.bindings]
    assert [row["upstream_release_id"] for row in releases] == [expected_ids[i] for i in staged]
    if len(staged) == 1:
        assert ref["source"]["status"] == "resolved"
        assert ref["source"]["value"] == snapshots[0]
    else:
        assert ref["source"]["status"] == "ambiguous"
        assert {row["sha256"] for row in ref["source"]["candidate_versions"]} == {
            sha256(item.encode()).hexdigest() for item in snapshots
        }


@pytest.mark.parametrize(("damage", "reason"), [
    ("missing", "missing_events"), ("truncated", "invalid_events"),
    ("invalid_shape", "invalid_events"), ("removed_complete_line", "invalid_events"),
])
def test_v1_missing_or_corrupt_event_log_reports_incomplete(tmp_path, capsys, damage, reason):
    from ama.evidence.ledger import EvidenceLog
    from ama.evidence.lookup import main

    log = EvidenceLog(tmp_path, "test")
    manifest = {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 1}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    assert Resolver(tmp_path).claims("case") == {"status": "recorded", "claims": []}
    lane = log.lane("case", "parent", "t1")
    lane.claims([{"claim": "First", "evidence_ids": []}, {"claim": "Second", "evidence_ids": []}], stage="final")
    if damage == "missing":
        log.path.unlink()
    elif damage == "truncated":
        with log.path.open("ab") as stream:
            stream.write(b'{"event_id":')
    elif damage == "invalid_shape":
        log.path.write_bytes(log.path.read_bytes().replace(b'"stage":"final"', b'"stage":null'))
    else:
        manifest["grounding_events_sha256"] = log.fingerprint.hexdigest()
        path.write_text(json.dumps(manifest))
        log.path.write_bytes(log.path.read_bytes().splitlines(keepends=True)[0])
    resolver = Resolver(tmp_path)
    assert resolver.claims("case") == {"status": "incomplete", "reason": reason, "claims": []}
    assert resolver.lookup("case", "evt_1") == {"status": "incomplete", "reason": reason}
    assert main(["claims", str(tmp_path), "--episode", "case"]) == 1
    assert json.loads(capsys.readouterr().out)["reason"] == reason


def test_ambiguous_handoff_does_not_prevent_material_lookup(tmp_path):
    from ama.evidence.ledger import EvidenceLog
    from ama.evidence.sources import material, stable_id

    (tmp_path / "manifest.json").write_text(json.dumps(
        {"run_id": "test", "episode_ids": ["one", "two"], "grounding_schema_version": 1}
    ))
    log = EvidenceLog(tmp_path, "test")
    lane = log.lane("one", "parent", "t1")
    source = material(log.store, b"one fixed statement", identity="test", selector={"kind": "whole"})
    evidence_id = stable_id(source)
    history = []
    for n in range(2):
        call_id = f"call-{n}"
        text = f"fixed statement {n}"
        digest = log.store.put(text.encode())
        returned = lane.event("handoff", tool_call_id=call_id)
        lane.release(evidence_id, source, n, handoff_id=returned,
                     tool_call_id=call_id, message_sha256=digest)
        history.append({"role": "tool", "tool_call_id": call_id, "content": text})
    lane.request(history, [], [], 2, None)
    lane.claims([{"claim": "ambiguous delivery", "evidence_ids": [evidence_id]}], stage="final")
    lane.request(history, [], [], 2, "timed out")
    lane.claims([{"claim": "unconfirmed delivery", "evidence_ids": [evidence_id]}], stage="final")
    resolver = Resolver(tmp_path)
    first, second = resolver.claims("one")["claims"]
    resolved = resolver.lookup("one", first["claim_id"])["references"][0]
    assert resolved["handoff"]["status"] == "ambiguous"
    assert len(resolved["handoff"]["candidate_handoffs"]) == 2
    assert resolved["source"]["status"] == "resolved"
    unconfirmed = resolver.lookup("one", second["claim_id"])["references"][0]
    assert unconfirmed["visibility"] == "unconfirmed"
    assert unconfirmed["handoff"]["status"] == "missing"
    with pytest.raises(ValueError, match="unknown claim"):
        resolver.lookup("two", first["claim_id"])


@pytest.mark.parametrize("responses", [False, True])
def test_capture_the_actual_transport_payload(monkeypatch, responses):
    from io import BytesIO

    from ama.evidence.transport import request_capture
    from ama.model import Model
    from ama.responses_model import ResponsesModel

    monkeypatch.setenv("SYNTHETIC_GROUNDING_KEY", "secret-for-stub")
    logical = [{"role": "user", "content": "observed evidence"}]
    config = {"base_url": "https://synthetic.invalid", "model": "test",
              "api_key_env": "SYNTHETIC_GROUNDING_KEY"}
    if responses:
        model = ResponsesModel("test", {**config, "api": "responses"})
        reply = {"status": "completed", "output": [{"type": "message", "role": "assistant",
                             "content": [{"type": "output_text", "text": "reply"}]}]}
    else:
        model = Model("test", config)
        reply = {"choices": [{"message": {"role": "assistant", "content": "reply"}}]}
    sent = []

    def urlopen(request, **kwargs):
        sent.append(json.loads(request.data))
        return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    capture = []
    token = request_capture.set(capture)
    try:
        model.complete(logical)
    finally:
        request_capture.reset(token)
    assert capture == [("responses" if responses else "chat_completions"), sent[0]]
    assert "secret-for-stub" not in json.dumps(capture)
