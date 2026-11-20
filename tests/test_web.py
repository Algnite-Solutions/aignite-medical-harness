"""HTTP integration tests for the local UI; model replies are deterministic."""
import base64
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image
import pytest

from ama.image_analysis_tools import SII_IMAGE_TOOL
from ama.sii_image_service import SIIImageService, create_server as create_sii_server
from ama.model import ModelError, wire_messages
from ama.web import WebApp, create_server
from tests.support.fakes import FakeModel, call, calls


SECRET = "web-test-key-must-not-be-exposed"


def png_upload(name="scan.png"):
    stream = BytesIO()
    Image.new("RGB", (3, 2), (31, 127, 223)).save(stream, format="PNG")
    return {"name": name, "data_url": "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()}


def reasoning(text, **extra):
    return {"role": "assistant", "content": text, "reasoning_content": "Review the visible evidence.", **extra}


class Client:
    def __init__(self, app, server):
        self.app, self.server = app, server
        self.base = f"http://127.0.0.1:{server.server_port}"
        self.opener = build_opener(ProxyHandler({}))

    def request(self, path, payload=None, *, headers=None, method=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(self.base + path, data=data, method=method,
                          headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = self.opener.open(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            body = response.read()
            if "application/json" in response.headers.get("Content-Type", ""):
                body = json.loads(body)
            return response.status, body, response.headers

    def new_session(self, **overrides):
        status, session, _ = self.request("/api/sessions", {
            "model": "qwen35", "system": "Use the visible evidence.", "thinking": True,
            "temperature": 0.7, "max_calls": 4, "tools": [], **overrides,
        })
        assert status in {200, 201}, session
        return session

    def settled(self, session_id):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status, snapshot, _ = self.request(f"/api/sessions/{session_id}")
            assert status == 200, snapshot
            if snapshot["status"] != "running":
                return snapshot
            time.sleep(0.01)
        pytest.fail(f"Session did not settle: {session_id}")


@pytest.fixture
def serve(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_TEST_KEY", SECRET)
    config = tmp_path / "ama.json"
    config.write_text(json.dumps({"models": {
        name: {"model": "Qwen3.5-9B", "base_url": f"http://127.0.0.1:{port}/v1",
               "api_key_env": "WEB_TEST_KEY", "temperature": 1.0, "max_tokens": 32768,
               "chat_template_kwargs": {"enable_thinking": True}}
        for name, port in (("qwen35", 9), ("qwen35-b", 10))
    }}))
    servers = []

    def start(models=None, *, runs_root=None, app=None):
        models = models or {}

        def factory(name, model_config, timeout):
            model = models.get(name, FakeModel(reasoning("A final answer.")))
            model.name, model.config, model.timeout = name, copy.deepcopy(model_config), timeout
            model._key = SECRET
            return model

        if app is None:
            if "qwen35-b" in models:
                vision = models["qwen35-b"]
            else:
                import itertools
                vision = FakeModel()
                vision.replies = itertools.repeat(reasoning("A round visible opacity is present."))
            vision.config = {"model": "Qwen3.5-9B"}
            vision.last_finish_reason = "stop"
            sii_server = create_sii_server(SIIImageService(lambda: vision, lambda _: 0.7299845297), port=0)
            sii_thread = threading.Thread(target=sii_server.serve_forever, daemon=True)
            sii_thread.start()
            servers.append((sii_server, sii_thread))
            app = WebApp(config, runs_root or tmp_path / "runs", model_factory=factory)
            app.image_service_url = f"http://127.0.0.1:{sii_server.server_port}"
        server = create_server(app, port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        servers.append((server, thread))
        return Client(app, server)

    yield start
    for server, thread in reversed(servers):
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_http_config_static_page_and_session_settings_do_not_expose_keys(serve):
    model = FakeModel(reasoning("Done."))
    client = serve({"qwen35": model})
    assert client.server.server_address[0] == "127.0.0.1"
    with pytest.raises(ValueError, match="127.0.0.1"):
        create_server(client.app, host="0.0.0.0", port=0)
    status, page, headers = client.request("/")
    assert status == 200 and "text/html" in headers["Content-Type"]
    assert b"<html" in page.lower()
    for path, content_type in (("/app.js", "text/javascript"), ("/styles.css", "text/css")):
        status, asset, headers = client.request(path)
        assert status == 200 and content_type in headers["Content-Type"] and asset
    status, config, _ = client.request("/api/config")
    assert status == 200
    assert {item["id"] for item in config["models"]} == {"qwen35", "qwen35-b"}
    assert [item["name"] for item in config["tools"]] == [SII_IMAGE_TOOL]
    session = client.new_session(thinking=False, temperature=0.3, system="Custom system.")
    assert session["status"] == "idle"
    assert session["config"]["thinking"] is False
    assert model.config["temperature"] == 0.3
    assert model.config["chat_template_kwargs"]["enable_thinking"] is False
    status, listing, _ = client.request("/api/sessions")
    assert status == 200 and session["id"] in {item["id"] for item in listing["sessions"]}
    assert SECRET not in json.dumps([config, session, listing])
    assert not model.requests


def test_health_checks_expected_model_ids_without_external_requests(serve):
    requested = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            requested.append(self.path)
            data = [{"id": "Qwen3.5-9B"}] if self.path == "/ready/v1/models" else [{"id": "wrong-model"}]
            body = json.dumps({"data": data}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    try:
        client = serve()
        base = f"http://127.0.0.1:{provider.server_port}"
        client.app.models["qwen35"]["base_url"] = base + "/ready/v1"
        client.app.models["qwen35-b"]["base_url"] = base + "/wrong/v1"
        status, health, _ = client.request("/api/health")
        assert status == 200
        assert {row["id"]: row["ok"] for row in health["models"]} == {"qwen35": True, "qwen35-b": False}
        assert set(requested) == {"/ready/v1/models", "/wrong/v1/models"}
        assert SECRET not in json.dumps(health)
    finally:
        provider.shutdown()
        provider.server_close()
        thread.join(timeout=5)


def test_text_and_png_reach_agent_and_image_tool_with_durable_logs(serve):
    tool_reply = calls(call(SII_IMAGE_TOOL, '{"query":"Inspect visible structures","image_ids":["image-1"]}', "vision-call"))
    tool_reply["reasoning_content"] = "Ask the expert about the uploaded image."
    main = FakeModel(tool_reply, reasoning("image-1: The expert observed a uniform colored image."),
                     reasoning("A second image was uploaded."))
    expert_reasoning = "Inspect the colored field without inventing medical structures."
    expert = FakeModel(reasoning("image-1: A uniform blue field; no medical structure is visible.",
                                 reasoning_content=expert_reasoning))
    client = serve({"qwen35": main, "qwen35-b": expert})
    session = client.new_session(tools=[SII_IMAGE_TOOL])
    status, accepted, _ = client.request(f"/api/sessions/{session['id']}/messages", {
        "text": "Inspect this image.", "images": [png_upload()],
    })
    assert status in {200, 202}, accepted
    snapshot = client.settled(session["id"])
    assert snapshot["status"] == "idle", snapshot
    assert len(main.requests) == 2 and len(expert.requests) == 1
    parts = main.requests[0][0][-1]["content"]
    assert not any(part.get("type") == "image" for part in parts)
    assert "image-1" in json.dumps(parts)
    assert "Inspect this image." in json.dumps(parts)
    expert_parts = expert.requests[0][0][-1]["content"]
    assert "Describe this single image." in json.dumps(expert_parts)
    assert any(part.get("type") == "image" for part in expert_parts)
    kinds = [event["kind"] for event in snapshot["events"]]
    assert kinds == ["user_message", "model_start", "model_response", "tool_call", "tool_result",
                     "model_start", "model_response", "turn_end"]
    result = next(event for event in snapshot["events"] if event["kind"] == "tool_result")
    assert result["tool_call_id"] == "vision-call"
    assert result["metadata"]["reasoning_content"] == expert_reasoning
    assert result["metadata"]["status"] == "completed"
    assert result["metadata"]["confidence"] == 0.7299845297
    received = next(message for message in wire_messages(main.requests[1][0]) if message["role"] == "tool")
    assert '"confidence": 0.7300' in received["content"]
    assert json.JSONDecoder().raw_decode(received["content"])[0]["confidence"] == 0.73
    run_dir = Path(snapshot["run_dir"])
    trace = [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()]
    assert trace == snapshot["events"]
    assert (run_dir / "messages.json").is_file()
    status, exported, _ = client.request(f"/api/sessions/{session['id']}/export")
    assert status == 200 and exported["trace"] == trace
    assert "Inspect this image." in json.dumps(exported["messages"])
    assert expert_reasoning not in json.dumps(exported["messages"])
    assert SECRET not in json.dumps(exported)
    status, image_bytes, headers = client.request(f"/api/sessions/{session['id']}/images/image-1")
    assert status == 200 and headers["Content-Type"].startswith("image/png")
    assert Image.open(BytesIO(image_bytes)).size == (3, 2)
    cursor = trace[3]["sequence"]
    status, incremental, _ = client.request(f"/api/sessions/{session['id']}?after={cursor}")
    assert status == 200
    assert incremental["events"] == [event for event in trace if event["sequence"] > cursor]
    assert incremental["last_sequence"] == snapshot["last_sequence"]

    status, accepted, _ = client.request(f"/api/sessions/{session['id']}/messages", {"images": [png_upload()]})
    assert status in {200, 202}, accepted
    client.settled(session["id"])
    next_prompt = '\n'.join(part['text'] for part in main.requests[-1][0][-1]['content'] if part['type'] == 'text')
    assert 'Image IDs: image-2.' in next_prompt
    assert 'Replace N with an integer from 2 to 2 (inclusive)' in next_prompt


def test_busy_session_rejects_second_message_without_corrupting_history(serve):
    entered, release = threading.Event(), threading.Event()

    class BlockingModel(FakeModel):
        def complete(self, history, tools=None):
            entered.set()
            assert release.wait(timeout=5)
            return super().complete(history, tools)

    model = BlockingModel(reasoning("First message handled."))
    client = serve({"qwen35": model})
    session = client.new_session()
    path = f"/api/sessions/{session['id']}/messages"
    try:
        assert client.request(path, {"text": "first"})[0] in {200, 202}
        assert entered.wait(timeout=2)
        status, error, _ = client.request(path, {"text": "second"})
        assert status == 409, error
    finally:
        release.set()
    assert client.settled(session["id"])["status"] == "idle"
    assert len(model.requests) == 1
    assert "second" not in json.dumps(model.requests[0])


@pytest.mark.parametrize("upload", [
    {"name": "scan.png", "data_url": "data:image/png;base64,not-base64"},
    {"name": "scan.png", "data_url": "data:image/png;base64," + base64.b64encode(b"not an image").decode()},
    {"name": "scan.svg", "data_url": "data:image/svg+xml;base64," + base64.b64encode(b"<svg/>").decode()},
])
def test_invalid_upload_never_starts_model_or_adds_user_message(serve, upload):
    model = FakeModel(reasoning("Should not be used."))
    client = serve({"qwen35": model})
    session = client.new_session()
    status, error, _ = client.request(f"/api/sessions/{session['id']}/messages", {"images": [upload]})
    assert status in {400, 413, 415}, error
    snapshot = client.settled(session["id"])
    assert snapshot["status"] == "idle" and not snapshot["events"]
    assert not model.requests


def test_cross_origin_post_and_unknown_image_paths_are_rejected(serve):
    client = serve()
    status, error, _ = client.request("/api/sessions", {"model": "qwen35"}, headers={"Origin": "https://other.example"})
    assert status == 403, error
    session = client.new_session()
    for path in (f"/api/sessions/{session['id']}/images/missing", "/../ama.json",
                 f"/api/sessions/{session['id']}/images/%2e%2e%2fmanifest.json"):
        status, body, _ = client.request(path)
        assert status in {400, 404}, (path, body)
        assert SECRET not in str(body)


def test_failed_model_retains_trace_and_disallows_further_messages(serve):
    client = serve({"qwen35": FakeModel(ModelError("fixture upstream unavailable"))})
    session = client.new_session()
    path = f"/api/sessions/{session['id']}/messages"
    assert client.request(path, {"text": "Keep this input."})[0] in {200, 202}
    snapshot = client.settled(session["id"])
    assert snapshot["status"] == "failed"
    assert [event["kind"] for event in snapshot["events"]] == ["user_message", "model_start", "agent_error", "turn_end"]
    assert "fixture upstream unavailable" in json.dumps(snapshot["events"])
    status, exported, _ = client.request(f"/api/sessions/{session['id']}/export")
    assert status == 200 and "Keep this input." in json.dumps(exported["messages"])
    assert exported["trace"] == snapshot["events"]
    assert any(row["kind"] == "model_call" and "fixture upstream unavailable" in (row.get("error") or "")
               for row in exported["diagnostics"])
    assert client.request(path, {"text": "Do not continue."})[0] == 409


def test_restarted_app_lists_archived_history_and_exports_original_trace(serve, tmp_path):
    runs = tmp_path / "retained-runs"
    first = serve(runs_root=runs)
    session = first.new_session()
    path = f"/api/sessions/{session['id']}"
    assert first.request(path + "/messages", {"text": "Persist across restart."})[0] in {200, 202}
    snapshot = first.settled(session["id"])
    second = serve(runs_root=runs)
    status, listing, _ = second.request("/api/sessions")
    assert status == 200
    assert next(row for row in listing["sessions"] if row["id"] == session["id"])["status"] == "archived"
    status, restored, _ = second.request(path)
    assert status == 200 and restored["status"] == "archived"
    assert restored["events"] == snapshot["events"]
    status, exported, _ = second.request(path + "/export")
    assert status == 200 and exported["trace"] == snapshot["events"]
    assert "Persist across restart." in json.dumps(exported["messages"])
    assert second.request(path + "/messages", {"text": "Read only."})[0] == 409


def test_upload_without_reader_is_rejected_instead_of_sending_pixels(serve):
    model = FakeModel(reasoning('unused'))
    client = serve({'qwen35': model})
    session = client.new_session(tools=[])
    status, error, _ = client.request(f"/api/sessions/{session['id']}/messages", {'text': 'inspect', 'images': [png_upload()]})
    assert status == 400 and '影像专家' in error['error']
    assert not model.requests


def test_tools_page_exercises_one_sii_call_and_grounded_final_response(serve):
    from ama.tool_test_checks import CASES

    case = CASES[0]
    first = calls(call(SII_IMAGE_TOOL, json.dumps(case["arguments"]), "sii-read-1"))
    first["reasoning_content"] = "Review the supplied image."
    answer = ("image-1, SII score 0.73. "
              "<evidence_quote>A round visible opacity is present.</evidence_quote>")
    model = FakeModel(first, reasoning(answer))
    model.last_finish_reason = "stop"
    client = serve({"qwen35": model})
    status, config, _ = client.request("/api/tool-tests/config")
    assert status == 200 and [c["tool"] for c in config["cases"]] == [SII_IMAGE_TOOL]
    status, report, _ = client.request("/api/tool-tests", {
        "model": "qwen35", "cases": [{**case, "images": [png_upload()]}],
    })
    assert status == 202, report
    for _ in range(200):
        status, report, _ = client.request(f"/api/tool-tests/{report['id']}")
        assert status == 200
        if report["status"] != "running":
            break
        time.sleep(.01)
    assert report["passed"] == 1, report["cases"][0]["checks"]


def test_h20_profile_reports_model_pool_and_sii_health(serve, tmp_path, monkeypatch):
    reported = {
        "/v1/models": {"data": [{"id": "Qwen3.5-9B"}]},
        "/pool-health": {"replicas": [8010, 8011, 8013]},
        "/health": {"status": "ready", "version": "sii-confidence-v1.0.0"},
    }

    class Provider(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps(reported[self.path]).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.delenv("AMA_SII_IMAGE_SERVICE_URL", raising=False)
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as provider:
        thread = threading.Thread(target=provider.serve_forever)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{provider.server_port}"
            profile = json.loads(Path("ama.h20-sii.json").read_text())
            profile["models"]["qwen35"]["base_url"] = origin + "/v1"
            profile["server_model_pool"]["health_url"] = origin + "/pool-health"
            profile["sii_image_service"]["base_url"] = origin
            cfg = tmp_path / "ama.json"
            cfg.write_text(json.dumps(profile))
            app = WebApp(cfg, tmp_path / "runs")
            client = serve(app=app)
            code, health, _ = client.request("/api/health")
            assert code == 200
            assert health["models"] == [{"id": "qwen35", "ok": True}]
            assert (health["ready_replicas"], health["total_replicas"]) == (3, 4)
            assert health["sii_service"]["ok"]
            reported["/health"]["version"] = "old-domain-head"
            assert not client.request("/api/health")[1]["sii_service"]["ok"]
        finally:
            provider.shutdown()
            thread.join()
