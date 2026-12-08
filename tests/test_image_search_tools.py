"""Dummy HTTP service + FakeModel only; no DGX, real keys, images or patient data."""
from contextlib import contextmanager
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from urllib.error import URLError

import pytest

from ama import image_search_tools as search
from ama.agent import Agent
from ama.tools import Tool, load_tools
from tests.support.fakes import FakeModel, call, calls, decision
from tests.support.remote_tools import environment as remote_environment


# Synthetic format fixtures, not actual prepared-manifest paths or clinical data.
QUERY = "files/p10/p10000001/s50000001/00000000-0000-0000-0000-000000000001.jpg"
REFERENCE = "files/p11/p11000001/s050000002/00000000-0000-0000-0000-000000000002.jpg"
KEY = "dummy-test-key-not-a-real-credential"


def response():
    return {"results": [{
        "evidence_id": "mimic-train:050000002", "study_id": "050000002",
        "image_id": "00000000-0000-0000-0000-000000000002", "image_path": REFERENCE,
        "report": "SYNTHETIC REPORT\nNo actual clinical data.",
        "report_path": "reports/p11/p11000001/s050000002.txt", "split": "train", "score": 0.81,
    }], "similarity": "cosine", "elapsed_seconds": 0.25, "model": "google/medsiglip-448",
        "collection": "dummy-32-patient-gallery", "same_patient_excluded": True,
        "identical_image_excluded": True, "scope": "Dummy scope; not a stable enum."}


@pytest.fixture
def dummy(monkeypatch):
    state = {"status": 200, "payload": response(), "content_type": "application/json", "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            body = self.rfile.read(length)
            state["requests"].append({"path": self.path, "body": body, "headers": dict(self.headers)})
            if self.headers.get("X-API-Key") != KEY:
                status, payload = 401, b'{"error":"unauthorized"}'
            else:
                status = state["status"]
                payload = state.get("raw", json.dumps(state["payload"]).encode("utf-8"))
            self.send_response(status)
            self.send_header("Content-Type", state["content_type"])
            self.send_header("Content-Length", str(len(payload)))
            if status == 302:
                self.send_header("Location", "/must-not-follow")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    monkeypatch.setenv("MEDHEB_SEARCH_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setenv("MEDHEB_SEARCH_KEY", KEY)
    monkeypatch.delenv("MEDHEB_SEARCH_KEY_FILE", raising=False)
    # A proxy that cannot connect must never intercept this private API request.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_request_contract_and_complete_response_preserved(dummy):
    result = search.image_search(QUERY)
    assert json.loads(result.text) == dummy["payload"]
    assert result.images == [] and result.evidence_ids == ["mimic-train:050000002"]
    assert KEY not in result.text
    request, = dummy["requests"]
    assert request["path"] == "/search/image"
    assert json.loads(request["body"]) == {"image_path": QUERY, "top_k": 5}
    assert 1 <= len(request["body"]) <= 4096
    assert request["headers"]["Content-Type"] == "application/json"
    assert request["headers"]["X-Api-Key"] == KEY
    assert int(request["headers"]["Content-Length"]) == len(request["body"])
    assert json.loads(result.text)["results"][0]["study_id"] == "050000002"


def test_duplicate_study_results_preserved_but_citations_unique(dummy):
    second = copy.deepcopy(dummy["payload"]["results"][0])
    second["image_id"] = "00000000-0000-0000-0000-000000000003"
    second["image_path"] = REFERENCE.replace("000000000002.jpg", "000000000003.jpg")
    second["score"] = 0.70
    dummy["payload"]["results"].append(second)
    result = search.image_search(QUERY, top_k=2)
    assert len(json.loads(result.text)["results"]) == 2
    assert result.evidence_ids == ["mimic-train:050000002"]


def test_empty_and_short_results_are_not_padded(dummy):
    assert len(json.loads(search.image_search(QUERY, top_k=10).text)["results"]) == 1
    dummy["payload"]["results"] = []
    result = search.image_search(QUERY)
    assert json.loads(result.text)["results"] == [] and result.evidence_ids == []


def test_negative_cosine_and_runtime_collection_are_preserved(dummy):
    dummy["payload"]["results"][0]["score"] = -0.25
    dummy["payload"]["collection"] = "different-runtime-collection"
    dummy["payload"]["scope"] = "Different free-text deployment scope"
    dummy["payload"]["results"][0]["report"] = ""
    assert json.loads(search.image_search(QUERY).text) == dummy["payload"]


def test_server_image_paths_are_not_opened_locally(dummy, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("Image search attempted local file access")
    monkeypatch.setattr(Path, "open", fail)
    assert "error" not in json.loads(search.image_search(QUERY).text)


@pytest.mark.parametrize("top_k", [0, 11, True, False, 1.0, "5", None])
def test_invalid_top_k_never_sends_request(dummy, top_k):
    with pytest.raises(ValueError, match="top_k"):
        search.image_search(QUERY, top_k)
    assert dummy["requests"] == []


@pytest.mark.parametrize("path", ["", None, "x" * 513, "/" + QUERY, "../" + QUERY,
    "http://example.test/image.jpg", "data:image/jpeg;base64,xxx", QUERY.replace("/", "\\"),
    QUERY.replace(".jpg", ".png"), QUERY.replace("s50000001/", "s50000001/../"),
    "files/pXX/pPATIENT_ID/sSTUDY_ID/DICOM_ID.jpg"])
def test_invalid_image_paths_never_sends_request(dummy, path):
    with pytest.raises(ValueError, match="image_path"):
        search.image_search(path)
    assert dummy["requests"] == []


@pytest.mark.parametrize("status,error", [(400, "invalid_request_or_image"), (401, "unauthorized"),
    (404, "not_found"), (503, "retrieval_failed"), (501, "http_error"), (302, "http_error")])
def test_status_checked_before_parsing_error_body_and_redirects_not_followed(dummy, status, error):
    dummy.update(status=status, content_type="text/html", raw=("<html>" + KEY + "</html>").encode())
    result = search.image_search(QUERY)
    assert json.loads(result.text) == {"error": error, "http_status": status}
    assert result.evidence_ids == [] and KEY not in result.text
    assert len(dummy["requests"]) == 1


def test_missing_key_and_key_file(dummy, monkeypatch, tmp_path):
    monkeypatch.delenv("MEDHEB_SEARCH_KEY")
    assert json.loads(search.image_search(QUERY).text)["error"] == "client_configuration"
    assert dummy["requests"] == []
    key_file = tmp_path / "protected-key.txt"
    key_file.write_text(KEY + "\n", encoding="utf-8")
    monkeypatch.setenv("MEDHEB_SEARCH_KEY_FILE", str(key_file))
    assert "error" not in json.loads(search.image_search(QUERY).text)
    monkeypatch.setenv("MEDHEB_SEARCH_KEY_FILE", str(tmp_path / "missing"))
    result = search.image_search(QUERY)
    assert json.loads(result.text)["error"] == "client_configuration" and KEY not in result.text


@pytest.mark.parametrize("url", ["ftp://example.test", "http://user:password@example.test", "http://example.test?key=value",
                                     "http://example.test#fragment", "http://127.0.0.1:0", "http://example.test:99999"])
def test_invalid_configuration_not_exposed(dummy, monkeypatch, url):
    monkeypatch.setenv("MEDHEB_SEARCH_URL", url)
    result = search.image_search(QUERY)
    assert json.loads(result.text)["error"] == "client_configuration"
    assert url not in result.text and KEY not in result.text and not dummy["requests"]


@pytest.mark.parametrize("exception", [URLError("private-url-" + KEY), TimeoutError(KEY), ConnectionResetError(KEY)])
def test_transport_failure_and_timeout_are_sanitized(dummy, monkeypatch, exception):
    class Opener:
        def open(self, request, timeout):
            assert timeout == 180
            raise exception
    monkeypatch.setattr(search, "build_opener", lambda *args: Opener())
    result = search.image_search(QUERY)
    assert json.loads(result.text)["error"] == "transport_error"
    assert KEY not in result.text and result.evidence_ids == []


@pytest.mark.parametrize("field,value", [("same_patient_excluded", False), ("identical_image_excluded", 1),
    ("similarity", "dot"), ("results", {}), ("elapsed_seconds", float("nan")), ("elapsed_seconds", True),
    ("collection", ""), ("model", None)])
def test_invalid_top_level_payload_does_not_release_evidence(dummy, field, value):
    dummy["payload"][field] = value
    result = search.image_search(QUERY)
    assert json.loads(result.text)["error"] == "invalid_response" and not result.evidence_ids


@pytest.mark.parametrize("field,value", [("split", "test"), ("score", True), ("score", float("inf")),
    ("score", 1.01), ("study_id", 50000002), ("evidence_id", "wrong"), ("report", None),
    ("report_path", "../secret.txt"), ("image_id", "wrong"), ("image_path", QUERY)])
def test_invalid_reference_does_not_release_evidence(dummy, field, value):
    dummy["payload"]["results"][0][field] = value
    result = search.image_search(QUERY)
    assert json.loads(result.text)["error"] == "invalid_response" and not result.evidence_ids


def test_same_patient_exclusion_independently_checked(dummy):
    dummy["payload"]["results"][0]["image_path"] = REFERENCE.replace("p11/p11000001", "p10/p10000001")
    assert json.loads(search.image_search(QUERY).text)["error"] == "invalid_response"


def test_too_many_or_unsorted_results_rejected(dummy):
    second = copy.deepcopy(dummy["payload"]["results"][0])
    second["score"] = 0.90
    dummy["payload"]["results"].append(second)
    assert json.loads(search.image_search(QUERY, top_k=1).text)["error"] == "invalid_response"
    assert json.loads(search.image_search(QUERY, top_k=2).text)["error"] == "invalid_response"


@pytest.mark.parametrize("raw,content_type", [(b"not json", "application/json"), (b"[]", "application/json"),
    (b"\xff", "application/json"), (b"{}", "text/html")])
def test_malformed_response(dummy, raw, content_type):
    dummy.update(raw=raw, content_type=content_type)
    assert json.loads(search.image_search(QUERY).text)["error"] == "invalid_response"


def test_response_size_limit(dummy, monkeypatch):
    monkeypatch.setattr(search, "MAX_RESPONSE_BYTES", 5)
    assert json.loads(search.image_search(QUERY).text)["error"] == "response_too_large"


def test_loaded_tool_agent_round_trip_and_citations(dummy):
    tools = load_tools("src/ama/image_search_tools.py")
    assert [tool.name for tool in tools] == ["image_search"]
    arguments = json.dumps({"image_path": QUERY, "top_k": 2})
    model = FakeModel(calls(call("image_search", arguments, id="retrieve")), "Evidence: mimic-train:050000002")
    agent = Agent(model, tools=tools)
    assert agent.chat("Find a similar training case") == "Evidence: mimic-train:050000002"
    observation = agent.history[2]
    assert observation["role"] == "tool" and observation["tool_call_id"] == "retrieve"
    assert "SYNTHETIC REPORT\nNo actual clinical data." in observation["content"].replace("\\n", "\n")
    assert agent.evidence_ids == {"mimic-train:050000002"}
    assert observation in model.requests[1][0]
    assert KEY not in json.dumps(agent.history) and "base64" not in json.dumps(agent.history)
    assert len(agent.calls) == 2


def test_agent_handles_unknown_arguments_and_server_failure(dummy):
    dummy["status"] = 503
    model = FakeModel(calls(call("image_search", json.dumps({"image_path": QUERY, "unknown": 1}))),
                      calls(call("image_search", json.dumps({"image_path": QUERY}), id="retry-search")), "unavailable")
    agent = Agent(model, tools=search.TOOLS)
    assert agent.chat("Search") == "unavailable"
    assert len(dummy["requests"]) == 1 and agent.evidence_ids == set()
    assert json.loads(json.loads(agent.history[4]["content"])["text"])["http_status"] == 503


@pytest.fixture
def bound_dataset(tmp_path, monkeypatch):
    from PIL import Image
    from tests.support.data import write_dataset

    root = tmp_path / "data"
    (root / "artifacts").mkdir(parents=True)
    image = root / "artifacts/frontal.png"
    Image.new("RGB", (2, 2), "white").save(image)
    episode = {"id": "ep", "turns": [{"id": "t1", "evidence": [
        {"id": "frontal", "type": "image", "file": "artifacts/frontal.png"},
    ]}]}
    write_dataset(root, [episode])
    (root / "instructions.txt").write_text("Describe the observed image.")
    lookup = tmp_path / "query_lookup.json"
    lookup.write_text(json.dumps({hashlib.sha256(image.read_bytes()).hexdigest(): QUERY}))
    monkeypatch.setenv("MEDHEB_QUERY_LOOKUP", str(lookup))
    return root, episode, lookup


def test_runner_saves_retrieved_report_and_accepts_source_citation(dummy, bound_dataset, tmp_path):
    from ama.runner import execute
    from tests.support.data import messages, rows

    root, _, _ = bound_dataset
    model = FakeModel(calls(call("image_search", json.dumps({"image_id": "frontal"}), id="retrieve")),
                      decision(answer={"findings": "Synthetic prediction"}, citations=["mimic-train:050000002"]))
    run = execute(root, model, tools_path=Path("src/ama/image_search_tools.py"), runs_root=tmp_path / "runs")
    assert rows(run)[0]["termination"] == "completed"
    assert rows(run)[0]["decision"]["citations"] == ["mimic-train:050000002"]
    history = messages(run)
    assert any(message.get("tool_call_id") == "retrieve" and "SYNTHETIC REPORT" in message["content"]
               for message in history)
    assert json.loads(dummy["requests"][0]["body"])["image_path"] == QUERY
    assert KEY not in json.dumps(history)


@pytest.mark.parametrize("source", [
    "reports/p11/p11000001/s050000002.txt",
    "archive:mimic-cxr-reports.zip!/files/p11/p11000001/s050000002.txt",
])
def test_report_provenance_preserved_without_opening_files(dummy, monkeypatch, source):
    dummy["payload"]["results"][0]["report_path"] = source
    monkeypatch.setattr(Path, "open", lambda *args, **kwargs: pytest.fail("Opened report provenance"))
    result = search.image_search(QUERY)
    assert json.loads(result.text)["results"][0]["report_path"] == source
    assert result.evidence_ids == ["mimic-train:050000002"]


@pytest.mark.parametrize("source", [
    "archive:/reports.zip!/files/report.txt", "archive:../reports.zip!/files/report.txt",
    "archive:reports.zip!/../report.txt", "archive:reports.zip!//report.txt",
    "archive:reports.zip!/files/./report.txt", "archive:reports.zip!/files\\report.txt",
    "archive:reports.zip!/files/report.txt\x00", "archive:reports.zip!/http:report.txt",
    "archive:reports.zip", "archive:reports.tar!/files/report.txt",
    "archive:reports.zip!/", "archive:reports.zip!/nested.zip!/report.txt",
])
def test_invalid_archive_provenance_releases_no_evidence(dummy, source):
    dummy["payload"]["results"][0]["report_path"] = source
    result = search.image_search(QUERY)
    assert json.loads(result.text)["error"] == "invalid_response"
    assert result.evidence_ids == []



def test_episode_binding_reads_only_current_images_and_no_answers(dummy, bound_dataset, monkeypatch):
    root, episode, _ = bound_dataset
    other = {"id": "other", "turns": [{"id": "t1", "evidence": [
        {"id": "hidden", "type": "image", "file": "artifacts/missing.png"}]}]}
    (root / "episodes.jsonl").write_text(json.dumps(other) + "\n" + json.dumps(episode) + "\n")
    original = Path.open
    allowed = {"episodes.jsonl", "frontal.png", "query_lookup.json"}
    def guarded(path, *args, **kwargs):
        assert path.name in allowed, f"Unexpected read: {path.name}"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded)
    tool, = search.make_tools(root, "ep")
    assert tool.parameters["properties"]["image_id"]["enum"] == ["frontal"]
    assert QUERY not in json.dumps(tool.definition())
    assert "error" not in json.loads(tool.invoke('{"image_id":"frontal","top_k":2}').text)
    assert json.loads(dummy["requests"][0]["body"]) == {"image_path": QUERY, "top_k": 2}
    with pytest.raises(ValueError, match="image_id"):
        tool.invoke('{"image_id":"hidden"}')
    with pytest.raises(TypeError):
        tool.invoke(json.dumps({"image_path": QUERY}))
    assert len(dummy["requests"]) == 1


def test_unmapped_image_fails_locally_but_other_views_work(dummy, bound_dataset):
    root, episode, _ = bound_dataset
    (root / "artifacts/lateral.png").write_bytes(b"different image bytes")
    episode["turns"][0]["evidence"].append({"id": "lateral", "type": "image", "file": "artifacts/lateral.png"})
    (root / "episodes.jsonl").write_text(json.dumps(episode))
    tool, = search.make_tools(root, "ep")
    result = tool.invoke('{"image_id":"lateral"}')
    assert json.loads(result.text)["error"] == "query_not_prepared"
    assert not result.evidence_ids and not dummy["requests"]
    assert "error" not in json.loads(tool.invoke('{"image_id":"frontal"}').text)


@pytest.mark.parametrize("change", ["bytes", "missing", "traversal", "symlink", "duplicate", "multiturn"])
def test_binding_rejects_wrong_bytes_unsafe_paths_and_future_turns(dummy, bound_dataset, tmp_path, change):
    root, episode, _ = bound_dataset
    evidence = episode["turns"][0]["evidence"][0]
    if change == "bytes":
        (root / evidence["file"]).write_bytes(b"changed image")
    elif change == "missing":
        evidence["file"] = "artifacts/absent.png"
    elif change == "traversal":
        evidence["file"] = "../outside.png"
    elif change == "symlink":
        outside = tmp_path / "outside.png"
        outside.write_bytes(b"outside")
        (root / "artifacts/link.png").symlink_to(outside)
        evidence["file"] = "artifacts/link.png"
    elif change == "duplicate":
        episode["turns"][0]["evidence"].append(dict(evidence))
    else:
        episode["turns"].append({"id": "future", "evidence": []})
    (root / "episodes.jsonl").write_text(json.dumps(episode))
    if change == "bytes":
        tool, = search.make_tools(root, "ep")
        assert json.loads(tool.invoke('{"image_id":"frontal"}').text)["error"] == "query_not_prepared"
    else:
        with pytest.raises(ValueError):
            search.make_tools(root, "ep")
    assert not dummy["requests"]


@pytest.mark.parametrize("value", [[], {"not-a-hash": QUERY}, {"0" * 64: "../image.jpg"}])
def test_invalid_lookup_is_rejected(bound_dataset, value):
    root, _, lookup = bound_dataset
    lookup.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Invalid MEDHEB_QUERY_LOOKUP"):
        search.make_tools(root, "ep")


def test_binding_configuration_and_missing_episode(bound_dataset, monkeypatch):
    root, _, _ = bound_dataset
    with pytest.raises(ValueError, match="single-turn"):
        search.make_tools(root, "absent")
    with pytest.raises(ValueError, match="both"):
        search.make_tools(root, None)
    monkeypatch.delenv("MEDHEB_QUERY_LOOKUP")
    with pytest.raises(ValueError, match="Set MEDHEB_QUERY_LOOKUP"):
        search.make_tools(root, "ep")
    assert search.make_tools(None, None) is search.TOOLS


def scoped_response(dataset="MIMIC-CXR-JPG", modality="xray"):
    data = response()
    row = data["results"][0]
    row.update(dataset="MIMIC-CXR-JPG", collection=data["collection"], modality="xray",
               image_sha256="a"*64, decoded_pixel_sha256="b"*64, annotation_type="report", usage_scope="train_reference")
    data.update(api_version=2, datasets=["MIMIC-CXR-JPG"], collections=[data["collection"]],
                dataset="MIMIC-CXR-JPG", modality="xray", query_dataset="MIMIC-CXR-JPG",
                requested_dataset=dataset, requested_modality=modality, deduplicated=True,
                allow_unpartitioned=False)
    return data


def test_optional_scope_parameters_are_sent_in_json_and_citations_returned(dummy):
    dummy["payload"] = scoped_response()
    result = search.image_search(QUERY, 3, dataset="MIMIC-CXR-JPG", modality="xray")
    assert "error" not in json.loads(result.text)
    assert result.evidence_ids == ["mimic-train:050000002"]
    assert json.loads(dummy["requests"][0]["body"]) == {
        "image_path": QUERY, "top_k": 3, "dataset": "MIMIC-CXR-JPG", "modality": "xray"}


@pytest.mark.parametrize("field,value", [("dataset", "CheXpert-small"), ("modality", "mri"),
                                        ("usage_scope", "exploration_only_not_eval_safe"), ("duplicate_of", "owner")])
def test_scoped_response_outside_requested_pool_is_refused(dummy, field, value):
    dummy["payload"] = scoped_response()
    dummy["payload"]["results"][0][field] = value
    result = search.image_search(QUERY, dataset="MIMIC-CXR-JPG", modality="xray")
    assert json.loads(result.text)["error"] == "invalid_response" and result.evidence_ids == []


def test_scoped_class_annotations_are_preserved_without_fabricating_report(dummy):
    data = scoped_response("CheXpert-small", "xray")
    data.update(dataset="CheXpert-small", datasets=["CheXpert-small"])
    row = data["results"][0]
    row.update(dataset="CheXpert-small", annotation_type="class_label", labels={"Atelectasis": "1"},
               image_path="train/patient0001/study1/view.jpg", image_id="view", evidence_id="chexpert:example", report=None)
    dummy["payload"] = data
    result = search.image_search(QUERY, dataset="CheXpert-small", modality="xray")
    assert "error" not in json.loads(result.text)
    assert json.loads(result.text)["results"][0]["report"] is None
    assert result.evidence_ids == ["chexpert:example"]


def test_duplicate_scoped_reports_are_rejected(dummy):
    dummy["payload"] = scoped_response()
    second = copy.deepcopy(dummy["payload"]["results"][0])
    second.update(image_sha256="c"*64, evidence_id="mimic-train:050000003", study_id="050000003", score=.7,
                  image_id="00000000-0000-0000-0000-000000000003")
    second["image_path"] = second["image_path"].replace("s050000002", "s050000003").replace("000000000002.jpg", "000000000003.jpg")
    dummy["payload"]["results"].append(second)
    assert json.loads(search.image_search(QUERY, dataset="MIMIC-CXR-JPG", modality="xray").text)["error"] == "invalid_response"


def test_bound_tool_exposes_filters_without_exposing_remote_query_paths(dummy, bound_dataset):
    root, _, _ = bound_dataset
    dummy["payload"] = scoped_response()
    tool, = search.make_tools(root, "ep")
    assert "dataset" in tool.parameters["properties"] and "modality" in tool.parameters["properties"]
    result = tool.invoke(json.dumps({"image_id": "frontal", "top_k": 3, "dataset": "MIMIC-CXR-JPG", "modality": "xray"}))
    assert "error" not in json.loads(result.text)
    assert json.loads(dummy["requests"][0]["body"])["dataset"] == "MIMIC-CXR-JPG"


@pytest.mark.parametrize("override", [None, {"top_k": 1}, {"top_k": True},
                                      {"dataset": "CheXpert-small"}, {"modality": "ct"}])
def test_fixed_retrieval_config_cli_round_trip(dummy, bound_dataset, tmp_path, monkeypatch, override):
    from ama.cli import main
    from ama.model import Model
    from tests.support.data import messages, rows

    root, _, _ = bound_dataset
    fixed = {"dataset": "MIMIC-CXR-JPG", "modality": "xray", "top_k": 3}
    config = tmp_path / "retrieval.json"
    config.write_text(json.dumps(fixed))
    dummy["payload"] = scoped_response()
    replies = []
    if override is not None:
        replies.append(calls(call("image_search", json.dumps({"image_id": "frontal", **override}), id="bad")))
    replies.extend([
        calls(call("image_search", '{"image_id":"frontal"}', id="good")),
        decision(answer={"findings": "Synthetic prediction"}, citations=["mimic-train:050000002"]),
    ])
    model = FakeModel(*replies)
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    assert main(["run", str(root), "--model", "test", "--tools", "src/ama/image_search_tools.py",
                 "--retrieval-config", str(config), "--runs-root", str(tmp_path / "runs")]) == 0
    run, = (tmp_path / "runs").iterdir()
    schema = model.requests[0][1][0]["function"]
    assert set(schema["parameters"]["properties"]) == {"image_id"}
    assert schema["parameters"]["required"] == ["image_id"]
    assert '"top_k": 3' in schema["description"]
    # Conflicting model calls must not send HTTP, while the corrected call uses fixed settings.
    assert len(dummy["requests"]) == 1
    assert json.loads(dummy["requests"][0]["body"]) == {"image_path": QUERY, **fixed}
    assert rows(run)[0]["decision"]["citations"] == ["mimic-train:050000002"]
    assert any(m.get("tool_call_id") == "good" and "SYNTHETIC REPORT" in m["content"]
               for m in model.requests[-1][0])
    if override is not None:
        assert any(m.get("tool_call_id") == "bad" and "fixed by the run" in m["content"]
                   for m in messages(run))
    config.write_text('{"top_k": 9}')
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["retrieval"] == {"mode": "tool", "fixed_arguments": fixed}
    assert KEY not in json.dumps(manifest) + json.dumps(messages(run))


def test_fixed_partial_scope_preserves_other_arguments_and_original_tool(dummy, bound_dataset):
    from ama.retrieval import configure_retrieval

    root, _, _ = bound_dataset
    original, = search.make_tools(root, "ep")
    fixed = {"top_k": 3}
    tool, = configure_retrieval([original], fixed)
    fixed["top_k"] = 9  # Caller mutation cannot change the running policy.
    assert "top_k" in original.parameters["properties"]
    assert set(tool.parameters["properties"]) == {"image_id", "dataset", "modality"}
    dummy["payload"] = scoped_response()
    result = tool.invoke('{"image_id":"frontal","top_k":3,"dataset":"MIMIC-CXR-JPG","modality":"xray"}')
    assert result.evidence_ids == ["mimic-train:050000002"]
    assert json.loads(dummy["requests"][0]["body"])["top_k"] == 3


def test_fixed_config_still_allows_model_to_answer_without_retrieval(dummy, bound_dataset, tmp_path):
    from ama.runner import execute
    from tests.support.data import rows

    root, _, _ = bound_dataset
    config = tmp_path / "retrieval.json"
    config.write_text('{"top_k": 3}')
    model = FakeModel(decision(answer={"findings": "Synthetic prediction"}))
    run = execute(root, model, tools_path="src/ama/image_search_tools.py", retrieval_config=config,
                  runs_root=tmp_path / "runs")
    assert rows(run)[0]["termination"] == "completed"
    assert not dummy["requests"]


@pytest.mark.parametrize("mode", ["off", "tool", "prefetch"])
def test_retrieval_modes_control_requests_context_and_citations(dummy, bound_dataset, tmp_path, mode):
    from ama.runner import execute
    from tests.support.data import messages, rows

    root, _, _ = bound_dataset
    dummy["payload"] = scoped_response()
    config = tmp_path / "retrieval.json"
    config.write_text('{"dataset":"MIMIC-CXR-JPG","modality":"xray","top_k":3}')
    cite = ["mimic-train:050000002"] if mode == "prefetch" else []
    model = FakeModel(decision(answer={"findings": "Synthetic"}, citations=cite))
    run = execute(root, model, tools_path="src/ama/image_search_tools.py", retrieval_mode=mode,
                  retrieval_config=config if mode != "off" else None, runs_root=tmp_path / "runs")
    history, definitions = model.requests[0]
    assert bool(definitions) is (mode == "tool")
    assert len(dummy["requests"]) == (1 if mode == "prefetch" else 0)
    assert ("SYNTHETIC REPORT" in json.dumps(history)) is (mode == "prefetch")
    assert rows(run)[0]["decision"]["citations"] == cite
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["retrieval"]["mode"] == mode
    if mode == "prefetch":
        assert not any(m["role"] == "tool" or m.get("tool_calls") for m in messages(run))
        stats = rows(run)[0]["retrieval"]
        assert stats["attempts"] == stats["successful_queries"] == 1
        events = rows(run, "diagnostics.jsonl")
        assert any(e["kind"] == "retrieval_prefetch" and e["success"] for e in events)
        assert any(e["kind"] == "evidence_release" and e.get("origin") == "prefetch" for e in events)


def test_off_needs_no_lookup_or_api_credentials(dummy, bound_dataset, tmp_path, monkeypatch):
    from ama.runner import execute

    root, _, _ = bound_dataset
    monkeypatch.delenv("MEDHEB_QUERY_LOOKUP")
    monkeypatch.delenv("MEDHEB_SEARCH_KEY")
    model = FakeModel(decision())
    execute(root, model, tools_path="src/ama/image_search_tools.py", retrieval_mode="off",
            runs_root=tmp_path / "runs")
    assert not dummy["requests"] and not model.requests[0][1]


def test_off_hides_remote_image_search_but_retains_other_tools(remote_environment, tmp_path, monkeypatch):
    from ama.runner import execute

    dataset, _, _, client = remote_environment
    original_session = client.session

    @contextmanager
    def session_with_search(*args):
        with original_session(*args) as session:
            session.tools.append(Tool("image_search", "Synthetic search", {"type": "object"}, dict))
            yield session

    monkeypatch.setattr(client, "session", session_with_search)
    model = FakeModel(decision("t1"), decision("t2"))
    execute(dataset, model, episode_ids=["case-A"], remote_tools=client, retrieval_mode="off",
            runs_root=tmp_path / "runs")
    assert len(model.requests) == 2
    for _, definitions in model.requests:
        assert [tool["function"]["name"] for tool in definitions] == ["read"]


def test_prefetch_failure_is_visible_without_releasing_citations(dummy, bound_dataset, tmp_path):
    from ama.runner import execute
    from tests.support.data import rows

    root, _, _ = bound_dataset
    dummy["status"] = 503
    model = FakeModel(decision())
    run = execute(root, model, tools_path="src/ama/image_search_tools.py", retrieval_mode="prefetch",
                  runs_root=tmp_path / "runs")
    assert "retrieval_failed" in json.dumps(model.requests[0][0])
    assert rows(run)[0]["retrieval"]["successful_queries"] == 0
    assert not any(e["kind"] == "evidence_release" and e.get("origin") == "prefetch"
                   for e in rows(run, "diagnostics.jsonl"))


def test_prefetch_chat_does_not_repeat_on_human_followup(dummy, bound_dataset, tmp_path):
    from ama.runner import execute

    root, _, _ = bound_dataset
    model = FakeModel("first", "followup")
    inputs = iter(["why?", "/quit"])
    execute(root, model, mode="chat", episode_ids=["ep"], tools_path="src/ama/image_search_tools.py",
            retrieval_mode="prefetch", input_fn=lambda _: next(inputs), runs_root=tmp_path / "runs")
    assert len(model.requests) == 2 and len(dummy["requests"]) == 1
