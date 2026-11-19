"""Tool-test UI integration: real HTTP/Agent/Recorder, deterministic providers.

These tests exercise orchestration and verdicts without remote APIs. The separate
test_medical_tools_e2e.py suite and manual /tools runs exercise live providers.
"""
from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import pytest

from ama import web
from ama.model import ModelError
from tests.support.fakes import FakeModel as BaseFakeModel, call, calls
from tests.test_web import SECRET, png_upload, reasoning, serve  # noqa: F401


PUBMED_ARGS = {"query": "psoriasis", "retmax": 1, "abstract": True}
PUBMED_ROW = {"pmid": "12345678", "title": "A fixture article about psoriasis",
              "abstract": "A controlled fixture abstract with relevant observations.",
              "url": "https://pubmed.ncbi.nlm.nih.gov/12345678/"}
FINAL = "12345678 — A fixture article about psoriasis. The study reports relevant observations."


class FakeModel(BaseFakeModel):
    """Include the finish reasons required by the strict E2E verdict."""
    def complete(self, history, tools=None):
        response = super().complete(history, tools)
        self.last_finish_reason = "tool_calls" if response.get("tool_calls") else "stop"
        return response


def request_call(tool="pubmed_search", arguments=None, call_id="requested-tool"):
    reply = calls(call(tool, json.dumps(arguments if arguments is not None else PUBMED_ARGS), call_id))
    reply["reasoning_content"] = "Use the requested tool to retrieve the actual evidence."
    return reply


def start_job(client, cases=None, **extra):
    status, job, _ = client.request("/api/tool-tests", {
        "model": "qwen35", "cases": cases or [{"tool": "pubmed_search", "arguments": PUBMED_ARGS}],
        **extra,
    })
    assert status == 202, job
    return job


def settled_job(client, job_id):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        status, job, _ = client.request(f"/api/tool-tests/{job_id}")
        assert status == 200, job
        if job["status"] != "running":
            return job
        time.sleep(0.01)
    pytest.fail(f"Tool-test job did not settle: {job_id}")


@pytest.fixture
def provider(monkeypatch):
    """Replace only the PubMed provider, retaining real tool schema and Agent."""
    from ama.medical_tools import DISABLED_RETRIEVAL_TOOLS
    original = web.load_tools
    invoked = []
    output = {"value": [PUBMED_ROW]}

    def handler(**arguments):
        invoked.append(arguments)
        result = output["value"]
        if isinstance(result, Exception):
            raise result
        return result

    def load(*args, **kwargs):
        # Test-only registration exercises the old orchestration without enabling
        # retrieval in the production catalog.
        return [replace(tool, handler=handler) if tool.name == "pubmed_search" else tool
                for tool in original(*args, **kwargs) + DISABLED_RETRIEVAL_TOOLS]

    monkeypatch.setattr(web, "load_tools", load)
    monkeypatch.setattr('ama.tool_test_checks.make_tools',lambda: original('src/ama/medical_tools.py') + DISABLED_RETRIEVAL_TOOLS)
    return invoked, output


def test_tool_test_page_and_config_are_local_and_describe_real_cases(serve):
    client = serve()
    for path, expected in (("/tools", "text/html"), ("/tools.js", "text/javascript"),
                           ("/tools.css", "text/css")):
        status, body, headers = client.request(path)
        assert status == 200 and body and expected in headers["Content-Type"]
        assert "default-src 'self'" in headers["Content-Security-Policy"]
    status, config, _ = client.request("/api/tool-tests/config")
    assert status == 200
    assert {case["tool"] for case in config["cases"]} == {"pubmed_search", "analyze_images"}
    assert all(isinstance(case["arguments"], dict) and case["title"] for case in config["cases"])
    assert config["defaults"]["model"] == "qwen35"
    assert isinstance(config["example_available"], bool)
    assert SECRET not in json.dumps(config)


@pytest.mark.parametrize('tool',['paper_fulltext','clinical_trial_search'])
def test_disabled_tool_cannot_be_enabled_by_a_raw_http_request(serve,tool):
    main=FakeModel(reasoning('Must not execute'))
    client=serve({'qwen35':main})
    assert client.request('/api/sessions',{'tools':[tool]})[0]==400
    status,error,_=client.request('/api/tool-tests',{'model':'qwen35','cases':[{'tool':tool,'arguments':{}}]})
    assert status==400 and not main.requests
    assert client.request('/api/tool-tests')[1]['runs']==[]


def test_success_requires_agent_tool_agent_and_persists_export_after_restart(serve, provider, tmp_path):
    main = FakeModel(request_call(), reasoning(FINAL))
    runs = tmp_path / "retained"
    client = serve({"qwen35": main}, runs_root=runs)
    accepted = start_job(client)
    job = settled_job(client, accepted["id"])
    assert job["status"] == "passed" and job["passed"] == job["total"] == 1, job
    case = job["cases"][0]
    assert case["status"] == "passed" and case["final"] == FINAL
    assert case["checks"] and all(check["passed"] for check in case["checks"]), case
    assert provider[0] == [PUBMED_ARGS]
    assert len(main.requests) == 2
    second_history = main.requests[1][0]
    assert any(row["role"] == "tool" and "12345678" in row["content"] for row in second_history)
    status, exported, headers = client.request(f"/api/tool-tests/{job['id']}/export")
    assert status == 200 and "attachment" in headers["Content-Disposition"]
    assert exported["report"] == job
    session = exported["sessions"][case["session_id"]]
    assert [event["kind"] for event in session["trace"]] == [
        "user_message", "model_start", "model_response", "tool_call", "tool_result",
        "model_start", "model_response", "turn_end"]
    assert all(event["reasoning_content"] for event in session["trace"] if event["kind"] == "model_response")
    assert SECRET not in json.dumps(exported)
    # A test's evidence is immutable through the chat API after completion.
    assert client.request(f"/api/sessions/{case['session_id']}")[1]["status"] == "archived"
    status, error, _ = client.request(f"/api/sessions/{case['session_id']}/messages", {"text": "Change this evidence"})
    assert status == 409, error
    assert client.request(f"/api/tool-tests/{job['id']}/export")[1] == exported
    report_path = runs / "tool-tests" / job["id"] / "report.json"
    assert json.loads(report_path.read_text()) == job
    restarted = serve(runs_root=runs)
    assert restarted.request(f"/api/tool-tests/{job['id']}")[1] == job
    assert restarted.request(f"/api/tool-tests/{job['id']}/export")[1] == exported
    listing = restarted.request("/api/tool-tests")[1]["runs"]
    assert any(row["id"] == job["id"] and row["status"] == "passed" for row in listing)


@pytest.mark.parametrize("failure", ["no_call", "wrong_arguments", "provider_error", "empty_result", "ungrounded_answer", "missing_reasoning"])
def test_failed_chain_cannot_be_reported_as_passed(serve, provider, failure):
    args = {**PUBMED_ARGS, "query": "silently changed"} if failure == "wrong_arguments" else PUBMED_ARGS
    first = request_call(arguments=args)
    final = reasoning("Unrelated answer without evidence." if failure == "ungrounded_answer" else FINAL)
    if failure == "missing_reasoning":
        first.pop("reasoning_content")
    if failure == "provider_error":
        provider[1]["value"] = {"error": "Fixture upstream unavailable"}
    if failure == "empty_result":
        provider[1]["value"] = []
    main = FakeModel(final) if failure == "no_call" else FakeModel(first, final)
    client = serve({"qwen35": main})
    job = settled_job(client, start_job(client)["id"])
    assert job["status"] == "failed" and job["passed"] == 0, job
    case = job["cases"][0]
    assert case["status"] == "failed" and any(not check["passed"] for check in case["checks"]), case
    assert all(isinstance(check["detail"], str) for check in case["checks"])
    status, exported, _ = client.request(f"/api/tool-tests/{job['id']}/export")
    assert status == 200 and exported["sessions"][case["session_id"]]["trace"]


def test_batch_continues_after_model_failure_and_keeps_both_reports(serve, provider):
    main = FakeModel(ModelError("Fixture initial model failure"), request_call(), reasoning(FINAL))
    client = serve({"qwen35": main})
    job = settled_job(client, start_job(client, [
        {"tool": "paper_fulltext", "arguments": {"pmcid": "PMC7092803", "section": "abstract", "max_chars": 2000}},
        {"tool": "pubmed_search", "arguments": PUBMED_ARGS},
    ])["id"])
    assert job["status"] == "failed" and job["passed"] == 1 and job["total"] == 2, job
    assert [row["status"] for row in job["cases"]] == ["failed", "passed"]
    assert provider[0] == [PUBMED_ARGS]
    assert len({row["session_id"] for row in job["cases"]}) == 2


@pytest.mark.parametrize("case", [
    {"tool": "not_registered", "arguments": {}},
    {"tool": "pubmed_search", "arguments": {"query": "x", "retmax": "one"}},
    {"tool": "pubmed_search", "arguments": {"query": "x", "unknown": True}},
    {"tool": "pubmed_search", "arguments": {"retmax": 1}},
    {"tool": "analyze_images", "arguments": {"query": "Inspect", "image_ids": ["image-1"]}},
    {"tool": "analyze_images", "arguments": {"query": "Inspect", "image_ids": ["image-1"]},
     "images": [{"name": "bad.png", "data_url": "data:image/png;base64,bad"}]},
])
def test_invalid_case_is_rejected_before_any_model_call(serve, case):
    main = FakeModel(reasoning("Must never be invoked."))
    client = serve({"qwen35": main})
    status, error, _ = client.request("/api/tool-tests", {"model": "qwen35", "cases": [case]})
    assert status in {400, 413, 415}, error
    assert not main.requests
    assert client.request("/api/tool-tests")[1]["runs"] == []


def test_all_cases_are_preflighted_before_any_part_of_batch_runs(serve):
    main = FakeModel(reasoning("Must never be invoked."))
    client = serve({"qwen35": main})
    status, error, _ = client.request("/api/tool-tests", {"model": "qwen35", "cases": [
        {"tool": "pubmed_search", "arguments": PUBMED_ARGS},
        {"tool": "analyze_images", "arguments": {"query": "Inspect", "image_ids": ["image-1"]}},
    ]})
    assert status == 400, error
    assert not main.requests
    assert client.request("/api/tool-tests")[1]["runs"] == []


def test_running_job_rejects_duplicate_and_port_conflict_before_restart_recovery(serve, provider, tmp_path):
    entered, release = threading.Event(), threading.Event()

    class BlockingModel(FakeModel):
        def complete(self, history, tools=None):
            entered.set()
            assert release.wait(timeout=5)
            return super().complete(history, tools)

    main = BlockingModel(request_call(), reasoning(FINAL))
    client = serve({"qwen35": main})
    job = start_job(client)
    try:
        assert entered.wait(timeout=2)
        status, error, _ = client.request("/api/tool-tests", {
            "model": "qwen35", "cases": [{"tool": "pubmed_search", "arguments": PUBMED_ARGS}]})
        assert status == 409, error
        # An accidental second launch fails to bind and must not mark the
        # original server's still-running work as interrupted.
        conflicting = web.WebApp(client.app.config_path, client.app.runs_root,
                                 model_factory=client.app.model_factory)
        with pytest.raises(OSError):
            web.create_server(conflicting, port=client.server.server_port)
        assert client.request(f"/api/tool-tests/{job['id']}")[1]["status"] == "running"
        # Recover a snapshot as if the old process died; do not run two apps
        # against the same mutable report while the original worker is alive.
        persisted = client.request(f"/api/tool-tests/{job['id']}")[1]
        recovered_root = tmp_path / "recovered"
        recovered_report = recovered_root / "tool-tests" / job["id"] / "report.json"
        recovered_report.parent.mkdir(parents=True)
        recovered_report.write_text(json.dumps(persisted))
        restarted = serve(runs_root=recovered_root)
        status, restored, _ = restarted.request(f"/api/tool-tests/{job['id']}")
        assert status == 200 and restored["status"] == "interrupted", restored
    finally:
        release.set()
    assert settled_job(client, job["id"])["status"] == "passed"
    assert provider[0] == [PUBMED_ARGS]


def test_uploaded_image_reaches_expert_and_expert_reasoning_stays_out_of_tool_message(serve):
    arguments = {"query": "Describe visible structures and limitations", "image_ids": ["image-1"]}
    observation = "A uniform blue field is visible, without recognizable medical structures."
    answer = f"image-1: <evidence_quote>{observation}</evidence_quote> Clinical interpretation is limited."
    main = FakeModel(request_call("analyze_images", arguments), reasoning(answer))
    expert_reasoning = "Inspect the actual uploaded pixels without inventing medical structures."
    expert = FakeModel(reasoning("image-1: " + observation, reasoning_content=expert_reasoning))
    client = serve({"qwen35": main, "qwen35-b": expert})
    accepted = start_job(client, [{"tool": "analyze_images", "arguments": arguments, "images": [png_upload()]}])
    job = settled_job(client, accepted["id"])
    assert job["status"] == "passed", job
    assert len(main.requests) == 2 and len(expert.requests) == 1
    assert any(part.get("type") == "image" for part in expert.requests[0][0][-1]["content"])
    status, export, _ = client.request(f"/api/tool-tests/{job['id']}/export")
    assert status == 200
    session = export["sessions"][job["cases"][0]["session_id"]]
    result = next(row for row in session["trace"] if row["kind"] == "tool_result")
    assert result["metadata"]["reasoning_content"] == expert_reasoning
    assert expert_reasoning not in json.dumps(session["messages"])
    assert "data:image" not in json.dumps(export)
