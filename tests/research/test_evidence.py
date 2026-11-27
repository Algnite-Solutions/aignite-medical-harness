from base64 import b64decode
from hashlib import sha256
from io import BytesIO
import json
import subprocess
import sys

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from PIL import Image
import pytest

from ama.evidence.ledger import EvidenceLog
from ama.evidence.lookup import Resolver, _check_event
from ama.evidence.sources import pointer_get
from ama.runner import execute
from tests.research.test_research import SyntheticRuntime, config, dataset
from tests.support.fakes import FakeModel, call, calls
from tests.support.portable_io import portable_fixture_io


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
        # The answer cites the sub-agent's evidence; the first sentence adopts its sealed claim by ID.
        sealed = delivered["claim_evidence"][0]["evidence_id"]
        return {"role": "assistant", "content": json.dumps(
            {"answer": {"value": value, "evidence_ids": [eid]},
             "reasoning": [{"text": f"The result was {value}.", "evidence_ids": [sealed]},
                            {"text": "The original evidence was presented.", "evidence_ids": ["values"]}]})}


@pytest.mark.parametrize(("responses", "bbox", "filename"), [
    (False, None, "scan.jpg"), (True, [1, 1, 4, 3], "scan.png"),
])
def test_delegated_image_read_sends_pixels_and_seals_without_execution(tmp_path, monkeypatch, responses, bbox, filename):
    from ama.model import Model
    from ama.research import session
    from ama.responses_model import ResponsesModel

    portable_fixture_io(monkeypatch)
    monkeypatch.setattr(session, "DockerRuntime", EvidenceRuntime)
    monkeypatch.setenv("SYNTHETIC_GROUNDING_KEY", "secret-for-stub")
    config_data = {"base_url": "https://synthetic.invalid", "model": "vision",
                   "api_key_env": "SYNTHETIC_GROUNDING_KEY"}
    child = ResponsesModel("child", {**config_data, "api": "responses"}) if responses else Model("child", config_data)
    monkeypatch.setattr(session.Model, "from_config", lambda *_args, **_kwargs: child)

    ds = dataset(tmp_path / "dataset")
    scan = Image.new("RGB", (5, 4), color="blue")
    scan.putpixel((1, 1), (255, 0, 0))
    scan.save(ds / filename)
    original = (ds / filename).read_bytes()
    episodes = ds / "episodes.jsonl"
    case = json.loads(episodes.read_bytes())
    case["turns"] = case["turns"][:1]
    case["turns"][0]["evidence"].append({"id": "scan", "file": filename})
    episodes.write_text(json.dumps(case) + "\n", encoding="utf-8")
    path = f"/input/resources/{sha256(filename.encode()).hexdigest()[:20]}{(ds / filename).suffix}"
    arguments = {"path": path}
    if bbox:
        arguments["bbox"] = bbox

    requests = []

    def submission(evidence_ids, write_id, submit_id):
        body = {"findings": {"value": "a red pixel"}, "method": "Viewed the image attachment",
                "limitations": ["Synthetic image"], "artifacts": [],
                "claims": [{"claim": "The image contains a red pixel", "evidence_ids": evidence_ids}]}
        return [tool("sandbox_write_file", {"path": "result.json", "text": json.dumps(body)}, write_id),
                tool("research_submit", {"path": "result.json"}, submit_id)]

    def urlopen(request, **kwargs):
        payload = json.loads(request.data)
        requests.append(payload)
        if len(requests) == 1:
            requests_to_run = [tool("research_read_image", {"path": "/input/targets.jsonl"}, "denied"),
                               tool("research_read_image", {"path": path, "bbox": [-1, 0, 1, 1]}, "invalid"),
                               tool("research_read_image", arguments, "view"),
                               *submission([], "early-write", "early-submit")]
        else:
            assert len(requests) == 2
            inputs = payload["input" if responses else "messages"]
            output = {item.get("call_id", item.get("tool_call_id")):
                      item.get("output", item.get("content")) for item in inputs}
            assert "outside the staged manifest" in output["denied"]
            assert "region out of bounds" in output["invalid"]
            assert "execute analysis successfully before submission" in output["early-submit"]
            eid = json.loads(output["view"])["result"]["evidence_id"]
            parts = [part for item in inputs if isinstance(item.get("content"), list) for part in item["content"]]
            attachment, = [part["image_url"] for part in parts if part["type"] in {"input_image", "image_url"}]
            url = attachment if responses else attachment["url"]
            pixels = b64decode(url.split(",", 1)[1])
            with Image.open(BytesIO(pixels)) as received, Image.open(BytesIO(original)) as staged:
                expected = staged.crop(bbox) if bbox else staged
                assert received.size == expected.size and received.tobytes() == expected.tobytes()
            if not bbox:
                assert original == pixels
            requests_to_run = submission([eid], "write", "submit")
        if responses:
            reply = {"status": "completed", "output": [
                {"type": "function_call", "call_id": item["id"], **item["function"]}
                for item in requests_to_run]}
        else:
            reply = {"choices": [{"message": calls(*requests_to_run)}]}
        return BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    run = execute(ds, GroundedParent(), research_config=config(), grounding=True, runs_root=tmp_path / "runs")
    resolver = Resolver(run)
    final = [claim for claim in resolver.claims("case")["claims"] if claim["stage"] == "final"]
    assert len(final) == 3, (run / "diagnostics.jsonl").read_text()
    ref, = resolver.lookup("case", final[0]["claim_id"])["references"]
    assert ref["visibility"] == "visible" and ref["handoff"]["status"] == "handoff"
    child_claim, = ref["handoff"]["child_claim_ids"]
    child_ref, = resolver.lookup("case", child_claim)["references"]
    assert child_ref["visibility"] == "visible"
    submission_id = ref["handoff"]["evidence_ids"][0]
    by_submission = resolver.lookup_submission("case", submission_id, ref["evidence_id"])
    assert by_submission["status"] == "recorded"
    result, = by_submission["claims"]
    assert result["claim"]["claim_id"] == child_claim
    binding, = result["references"]
    assert binding["image_read"]["status"] == "verified"
    read, = binding["image_read"]["reads"]
    assert read["tool_call_id"] == "view"
    assert read["model_request_id"] == result["claim"]["request_id"]
    assert resolver.events[read["tool_result_id"]]["status"] == "ok"
    assert read["image_sha256"] == binding["source"]["sha256"]
    with pytest.raises(ValueError, match="not cited in this submission"):
        resolver.lookup_submission("case", submission_id, "values")
    assert ref["source"]["status"] == "resolved"
    assert ref["source"]["access"] == "image_read"
    if bbox:
        assert ref["source"]["original_image_sha256"] == sha256(original).hexdigest()
        assert ref["source"]["value"]["original_region"] == bbox
    else:
        assert ref["source"]["sha256"] == sha256(original).hexdigest()
        assert ref["source"]["value"]["region"] == [0, 0, 5, 4]
    staged_job = run / "research" / ref["handoff"]["job_id"]
    trajectory = json.loads((staged_job / "trajectory.json").read_bytes())
    assert all(event["name"] != "sandbox_exec" for event in trajectory["tool_events"])
    request = resolver.events[read["model_request_id"]]
    blob = resolver.store.root / request["payload_sha256"]
    payload = blob.read_bytes()
    try:
        blob.write_bytes(b"{}")
        unverifiable = resolver.lookup_submission("case", submission_id, ref["evidence_id"])
        assert unverifiable["claims"][0]["references"][0]["image_read"]["status"] == "unconfirmed"
    finally:
        blob.write_bytes(payload)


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
    assert len(final) == 3, (run / "diagnostics.jsonl").read_text()
    primary = resolver.lookup("case", final[0]["claim_id"])["references"][0]
    assert primary["visibility"] == "visible"
    assert primary["handoff"]["status"] == "handoff"
    assert len(primary["handoff"]["child_claim_ids"]) == 1
    assert primary["source"]["status"] == "resolved"
    # A sentence that cites the sealed claim by ID follows it to the claim and to that claim's evidence.
    adopted = resolver.lookup("case", final[1]["claim_id"])["references"][0]
    assert adopted["visibility"] == "visible" and adopted["handoff"]["status"] == "handoff"
    assert adopted["source"]["selector"]["kind"] == "claim" and adopted["source"]["status"] == "resolved"
    assert adopted["source"]["value"] == {"claim": "Observed result", "evidence_ids": [child.selected_id]}
    chain = adopted["source"]["chain"]
    assert chain["status"] == "recorded" and chain["claim"]["stage"] == "sealed"
    upstream, = chain["references"]
    assert upstream["evidence_id"] == child.selected_id and upstream["visibility"] == "visible"
    direct = resolver.lookup("case", final[2]["claim_id"])["references"][0]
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
    assert row["decision"]["citations"] == [child.selected_id, adopted["evidence_id"], "values"]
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
        {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 2}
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
    manifest = {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 2}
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
        {"run_id": "test", "episode_ids": ["one", "two"], "grounding_schema_version": 2}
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


def test_old_events_still_read_their_targets_but_nothing_offers_them(tmp_path):
    # Events written before claims became evidence stay readable.
    row = {"run_id": "run", "episode_id": "case", "seq": 1, "event_id": "evt_1", "kind": "claim", "agent_id": "parent",
           "claim": "The lesion is in the right lung.", "evidence_ids": ["image"], "stage": "final", "request_id": None,
           "targets": ["answer"]}
    _check_event(row, 1, "run", {"case"})
    for damaged in ({**row, "agent_id": "job"}, {**row, "targets": "answer"}):
        with pytest.raises(ValueError, match="invalid grounding claim"):
            _check_event(damaged, 1, "run", {"case"})
    (tmp_path / "run").mkdir()
    (tmp_path / "job").mkdir()
    main = EvidenceLog(tmp_path / "run", "run").lane("case", "parent", "t1")
    for lane in (main, EvidenceLog(tmp_path / "job", "run").lane("case", "job")):
        offered = lane.record_claims_tool()
        assert "targets" not in offered.parameters["properties"]["claims"]["items"]["properties"]
        assert "returns the ID" in offered.description
    with pytest.raises(ValueError, match="unknown fields"):
        main.claims([{"claim": "A judgment.", "evidence_ids": [], "targets": ["answer"]}], stage="final")


def test_a_recorded_claim_is_evidence_that_a_later_claim_follows(tmp_path):
    from ama.evidence.sources import material

    (tmp_path / "manifest.json").write_text(json.dumps(
        {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 2}))
    log = EvidenceLog(tmp_path, "test")
    lane = log.lane("case", "parent", "t1")
    observation = material(log.store, b"observed material", identity="obs", selector={"kind": "whole"})
    history = [{"role": "user", "content": [{"type": "text", "text": "Evidence: obs"},
                                           {"type": "text", "text": "observed material"}]}]
    lane.release("obs", observation, 0, marker="Evidence: obs", part_index=0, parts=["observed material"])
    lane.request(history, [], [], 1, None)
    recorded = lane.record_claims_tool().invoke_call(json.dumps({"claims": [
        {"claim": "The material says so.", "evidence_ids": ["obs"]}]}), "c1")
    recorded_id, = recorded.evidence_ids
    assert recorded_id.startswith("ev_") and recorded_id in json.loads(recorded.text)["evidence_ids"]
    history.append({"role": "tool", "tool_call_id": "c1", "content": recorded.text})
    lane.tool_result("record_claims", "c1", "ok", recorded.text, recorded, 1)
    lane.request(history, [], [], 2, None)
    reply, claims = lane.final(json.dumps({
        "answer": {"value": "so", "evidence_ids": [recorded_id]},
        "reasoning": [{"text": "The answer rests on an earlier judgment.", "evidence_ids": [recorded_id, "obs"],
                       "boxes": [[4, 5, 6, 7]]}]}), decision=True)
    answer, sentence = claims
    assert [(unit["part"], unit["evidence_id"] != recorded_id) for unit in claims] == [("answer", True), ("reasoning", True)]
    assert sentence["sentence"] == 0 and sentence["boxes"] == [[4.0, 5.0, 6.0, 7.0]]
    assert json.loads(reply) == {"answer": "so", "citations": [recorded_id, "obs"],
                                 "reasoning_summary": "The answer rests on an earlier judgment.\nLocalization: [[4.0, 5.0, 6.0, 7.0]]"}
    events = [json.loads(line) for line in (tmp_path / "grounding" / "events.jsonl").read_text().splitlines()]
    assert [(row["part"], row.get("boxes")) for row in events if row["kind"] == "claim" and row["stage"] == "final"] == [
        ("answer", None), ("reasoning", [[4.0, 5.0, 6.0, 7.0]])]
    resolver = Resolver(tmp_path)
    adopted, = resolver.lookup("case", answer["event_id"])["references"]
    assert adopted["evidence_id"] == recorded_id
    assert adopted["visibility"] == "visible" and adopted["handoff"]["status"] == "direct"
    assert adopted["source"]["status"] == "resolved" and adopted["source"]["selector"]["kind"] == "claim"
    chain = adopted["source"]["chain"]
    assert chain["status"] == "recorded" and chain["claim"]["claim"] == "The material says so."
    assert chain["claim"]["stage"] == "process" and chain["claim"]["claim_id"] != answer["event_id"]
    origin, = chain["references"]
    assert origin["evidence_id"] == "obs" and origin["visibility"] == "visible"
    blob = tmp_path / "grounding" / "blobs" / adopted["source"]["sha256"]
    original = blob.read_bytes()
    try:
        blob.write_bytes(b"changed after the run")
        broken, = Resolver(tmp_path).lookup("case", answer["event_id"])["references"]
        assert broken["source"]["status"] == "version_mismatch" and "chain" not in broken["source"]
    finally:
        blob.write_bytes(original)


@pytest.mark.parametrize("reply", [
    '{"answer": "CT", "reasoning": []}',
    '{"answer": {"value": "CT", "evidence_ids": ["image"]}}',
    '{"answer": {"value": "CT", "evidence_ids": ["image"]}, "reasoning": "The scan is a CT."}',
    '{"answer": {"value": "CT", "evidence_ids": ["image"]}, "reasoning": [{"text": "A CT slice."}]}',
    '{"answer": {"value": "CT", "evidence_ids": ["image"]}, "reasoning": [{"text": "", "evidence_ids": []}]}',
    '{"answer": {"value": "CT", "evidence_ids": ["image"]}, "extra": 1, "reasoning": [{"text": "A CT slice.", "evidence_ids": []}]}',
    '{"answer": {"value": "CT", "evidence_ids": ["image"]}, "reasoning": [{"text": "A CT slice.", "evidence_ids": [], "boxes": [[0, 0, 1]]}]}',
    '{"answer": null, "citations": [], "reasoning_summary": "A decision written without units."}',
    'not json',
])
def test_invalid_final_replies_are_recorded_and_left_unchanged(tmp_path, reply):
    log = EvidenceLog(tmp_path, "run")
    lane = log.lane("case", "parent", "t1")
    assert lane.final(reply, decision=True) == (reply, None)
    events = [json.loads(line) for line in (tmp_path / "grounding" / "events.jsonl").read_text().splitlines()]
    assert [(row["kind"], row["stage"]) for row in events] == [("invalid_claims", "final")]


def test_chat_claims_and_replies_written_before_claims_were_evidence_still_work(tmp_path):
    log = EvidenceLog(tmp_path, "run")
    lane = log.lane("case", "parent", "t1")
    chat = '{"claims": [{"claim": "A first point.", "evidence_ids": []}]}'
    reply, claims = lane.final(chat, decision=False)
    assert reply == chat and claims[0]["claim"] == "A first point." and claims[0]["evidence_id"].startswith("ev_")
    rewritten, _ = lane.final('{"answer": 1, "reasoning_summary": "Legacy.", "claims": [{"claim": "A second point.", "evidence_ids": []}]}',
                             decision=True)
    assert json.loads(rewritten) == {"answer": 1, "reasoning_summary": "Legacy.", "citations": []}


def test_runs_of_the_earlier_protocol_stay_readable_but_are_not_evaluated(tmp_path):
    from ama.evidence.lookup import GROUNDING_SCHEMA_VERSION, GROUNDING_SCHEMA_VERSIONS
    from ama.process_eval.trace import RunTrace

    assert GROUNDING_SCHEMA_VERSION == 2 and GROUNDING_SCHEMA_VERSIONS == {1, 2}
    for version, recorded in ((1, True), (2, True), (3, False), (None, False)):
        (tmp_path / f"run{version}").mkdir()
        manifest = {"run_id": "test", "episode_ids": ["case"]}
        if version is not None:
            manifest["grounding_schema_version"] = version
        ((tmp_path / f"run{version}") / "manifest.json").write_text(json.dumps(manifest))
        resolver = Resolver(tmp_path / f"run{version}")
        assert resolver.recorded is recorded and resolver.schema == version
    # The evaluator follows answer and sentence claims, which a version 1 reply does not have.
    (tmp_path / "old").mkdir()
    (tmp_path / "old" / "manifest.json").write_text(json.dumps(
        {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 1}))
    (tmp_path / "old" / "grounding").mkdir()
    (tmp_path / "old" / "grounding" / "events.jsonl").touch()
    with pytest.raises(ValueError, match="evaluate it with the code of that protocol"):
        RunTrace(tmp_path / "old")


def test_a_chain_of_cited_claims_is_followed_without_a_depth_limit(tmp_path):
    from ama.evidence.sources import material
    from ama.process_eval import checks

    (tmp_path / "manifest.json").write_text(json.dumps(
        {"run_id": "test", "episode_ids": ["case"], "grounding_schema_version": 2}))
    log = EvidenceLog(tmp_path, "test")
    lane = log.lane("case", "parent", "t1")
    observation = material(log.store, b"pixels", identity="scan", media="image/png", selector={"kind": "whole"})
    history = [{"role": "user", "content": [{"type": "text", "text": "Evidence: scan"}, {"type": "text", "text": "pixels"}]}]
    lane.release("scan", observation, 0, marker="Evidence: scan", part_index=0, parts=["pixels"])
    lane.request(history, [], [], 1, None)
    # Each recorded judgment cites the one before it; the first cites the image.
    previous, depth = "scan", 12
    for step in range(depth):
        recorded = lane.record_claims_tool().invoke_call(json.dumps({"claims": [
            {"claim": f"Judgment {step}.", "evidence_ids": [previous]}]}), f"c{step}")
        previous, = recorded.evidence_ids
        history.append({"role": "tool", "tool_call_id": f"c{step}", "content": recorded.text})
        lane.tool_result("record_claims", f"c{step}", "ok", recorded.text, recorded, step + 1)
        lane.request(history, [], [], step + 2, None)
    reply, claims = lane.final(json.dumps({
        "answer": {"value": "done", "evidence_ids": [previous]},
        "reasoning": [{"text": "It follows.", "evidence_ids": [previous]}]}), decision=True)
    resolver = Resolver(tmp_path)
    references = resolver.lookup("case", claims[0]["event_id"])["references"]
    adopted, = references
    assert adopted["visibility"] == "visible" and adopted["source"]["chain"]["status"] == "recorded"
    levels, node = 0, adopted["source"]["chain"]
    while True:
        assert node["claim"]["claim"] == f"Judgment {depth - 1 - levels}."
        levels += 1
        further = [ref for ref in node["references"] if ref["source"]["selector"]["kind"] == "claim"]
        if not further:
            break
        node = further[0]["source"]["chain"]
    assert levels == depth and [ref["evidence_id"] for ref in node["references"]] == ["scan"]
    assert node["references"][0]["visibility"] == "visible"
    assert checks.image_proof(None, None, references) is True


class FumblingChild(FakeModel):
    """A sub-agent that, once its analysis has run, submits wrongly five times before getting it right."""

    def __init__(self):
        super().__init__()
        self.inner = GroundedChild(pdf=False, reads=False)
        without_claims = {"findings": {"value": 0.32}, "method": "Synthetic fixture",
                          "limitations": ["Synthetic data"], "artifacts": []}
        self.without_claims, self.pending = without_claims, None

    @staticmethod
    def executed(history):
        """The result of the tracked execution, as the sub-agent was shown it."""
        message = next(message for message in history if message.get("tool_call_id") == "execute")
        return json.loads(message["content"])["result"]

    def fumbles(self, history):
        eid = self.executed(history)["fields"][0]["evidence_id"]
        claims = [{"claim": "Observed result", "evidence_ids": [eid]}]
        write = lambda body, identifier: calls(tool(  # noqa: E731
            "sandbox_write_file", {"path": "result.json", "text": json.dumps(body)}, identifier))
        submit = lambda identifier: calls(tool("research_submit", {"path": "result.json"}, identifier))  # noqa: E731
        return [
            calls(tool("research_submit", {"path": "/input/context.json"}, "staged-input")),
            calls(tool("research_submit", {"path": "work/result.json"}, "no-file")),
            write(self.without_claims, "write-without-claims"), submit("submit-without-claims"),
            write({**self.without_claims, "artifacts": ["/work/result.json"], "claims": claims},
                  "write-absolute-artifact"), submit("submit-absolute-artifact"),
            write({**self.without_claims, "artifacts": ["missing.png"], "claims": claims},
                  "write-missing-artifact"), submit("submit-missing-artifact")]

    def complete(self, history, tools=None):
        self.requests.append(history.copy())
        if len(self.inner.requests) < 2:
            return self.inner.complete(history, tools)
        if self.pending is None:
            self.pending = self.fumbles(history)
        if self.pending:
            return self.pending.pop(0)
        if len(self.inner.requests) == 2:
            # GroundedChild reads the result of its execution from the last message; hand it that message again.
            history = [history[0], *(message for message in history if message.get("tool_call_id") == "execute")]
        return self.inner.complete(history, tools)


def test_a_rejected_submission_says_what_has_to_change(tmp_path, monkeypatch):
    from ama.research import session

    portable_fixture_io(monkeypatch)
    timeouts, child = [], FumblingChild()
    monkeypatch.setattr(session, "DockerRuntime", EvidenceRuntime)

    def factory(*args, **kwargs):
        timeouts.append(kwargs["timeout"])
        return child

    monkeypatch.setattr(session.Model, "from_config", factory)
    fixture = tmp_path / "values.json"
    fixture.write_text("[0.16, 0.48]", encoding="utf-8")
    options = config(inputs=[{"name": fixture.name, "path": fixture, "sha256": sha256(fixture.read_bytes()).hexdigest()}],
                     model_call_seconds=300)
    ds = dataset(tmp_path / "dataset")
    episodes = ds / "episodes.jsonl"
    case = json.loads(episodes.read_bytes())
    case["turns"] = case["turns"][:1]
    episodes.write_text(json.dumps(case) + "\n", encoding="utf-8")
    run = execute(ds, GroundedParent(), research_config=options, grounding=True, runs_root=tmp_path / "runs")
    # The sub-agent's model gets the configured limit on one call.
    assert timeouts == [300.0]
    events = [json.loads(line) for path in (run / "research").glob("*/events.jsonl")
              for line in path.read_text().splitlines() if line.strip()]
    rejected = [event["error"] for event in events if event["kind"] == "submission_rejected"]
    assert rejected == [
        "no readable submission file at /work/work/result.json (FileNotFoundError); write it with sandbox_write_file first",
        "submission needs exactly the fields artifacts, claims, findings, limitations, method; missing: claims; unexpected: none",
        "artifact path '/work/result.json' must be relative to /work, for example 'result.png'",
        "artifact 'missing.png' is not a readable file under /work (FileNotFoundError): "
        "list only files you wrote in /work, or leave artifacts empty"]
    assert any(event["kind"] == "research_sealed" for event in events)
    # Each message is what the sub-agent was shown, including the one for a path outside /work, which is
    # refused before a submission is recorded.
    trajectory = next((run / "research").glob("*/trajectory.json")).read_text()
    assert all(error in trajectory for error in rejected)
    assert "research_submit takes the path of a file under /work, for example /work/submission.json or " \
           "submission.json, not '/input/context.json'" in trajectory


def test_a_reply_in_one_code_fence_is_read_and_noted(tmp_path):
    from ama.evidence.sources import material

    log = EvidenceLog(tmp_path, "run")
    lane = log.lane("case", "parent", "t1")
    observation = material(log.store, b"pixels", identity="scan", media="image/png", selector={"kind": "whole"})
    history = [{"role": "user", "content": [{"type": "text", "text": "Evidence: image"}, {"type": "text", "text": "pixels"}]}]
    lane.release("image", observation, 0, marker="Evidence: image", part_index=0, parts=["pixels"])
    lane.request(history, [], [], 1, None)
    body = {"answer": {"value": "CT", "evidence_ids": ["image"]},
            "reasoning": [{"text": "A CT slice.", "evidence_ids": ["image"]}]}
    text = json.dumps(body)
    fence = chr(96) * 3
    for reply, notes in ((text, []), (f"{fence}json\n{text}\n{fence}", ["code_fence"]),
                         (f"{fence}\n{text}\n{fence}", ["code_fence"]), (f"{fence}JSON {text} {fence}", ["code_fence"])):
        decision, claims = lane.final(reply, decision=True)
        assert json.loads(decision)["answer"] == "CT" and claims and lane.reply_notes == notes
    # Prose around a fence is not a JSON reply. A claims array beside answer and reasoning is dropped and noted.
    prose = f"Here it is:\n{fence}json\n{text}\n{fence}"
    assert lane.final(prose, decision=True) == (prose, None) and lane.reply_notes == []
    decision, claims = lane.final(json.dumps({**body, "claims": body["reasoning"]}), decision=True)
    assert lane.reply_notes == ["claims_key"] and len(claims) == 2 and json.loads(decision)["answer"] == "CT"


def test_the_prompts_name_the_fields_and_paths_they_require():
    from ama.evidence.ledger import DECISION_PROMPT
    from ama.research.session import CHILD_SYSTEM

    assert "no claims array and no Markdown code fence" in DECISION_PROMPT and "Return a claims array" not in DECISION_PROMPT
    # The shape is spelled out, so that the value is not mistaken for the whole reply.
    assert '{"answer": {"value": <the dataset-defined answer or null>, "evidence_ids": [...]}, "reasoning": [{' in DECISION_PROMPT
    assert '"artifacts": ["path/relative/to/work"]' in CHILD_SYSTEM
    assert "Artifact paths are relative to /work" in CHILD_SYSTEM
    assert "written as /work/submission.json or submission.json" in CHILD_SYSTEM
