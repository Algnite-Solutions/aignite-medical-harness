"""Step tracing must survive tool execution and failed model requests."""
import json
from datetime import datetime

import pytest

from ama.model import ModelError
from ama.runner import execute
from ama.tools import Tool, ToolResult
from tests.support.fakes import FakeModel, call, calls
from tests.support.data import write_dataset


def dataset(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    write_dataset(root, [{"id": "ep", "turns": [{
        "id": "t1", "evidence": [{"id": "history", "text": "Visible research fixture."}],
    }]}])
    (root / "instructions.txt").write_text("Review the available evidence.")
    return root


def trace(path):
    return [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]


def history(path):
    return json.loads((path / "messages.json").read_text())["ep"]


def tool_reply(reasoning="Check the available evidence with inspect."):
    return dict(calls(call("inspect", "{}", "inspect-1")), reasoning_content=reasoning)


@pytest.mark.parametrize("mode", ["run", "chat"])
def test_reasoning_tool_and_final_steps_are_durable_ordered_and_visible(tmp_path, monkeypatch, capsys, mode):
    root = dataset(tmp_path)
    runs = tmp_path / "runs"
    invoked = []
    metadata = {"model": "visual-expert", "reasoning_content": "VLM trace kept outside the tool message.",
                "finish_reason": "stop", "cached": False}
    initial_reply = tool_reply()

    def inspect():
        # Reading real files inside the handler proves the previous reasoning was
        # committed before a slow or crashing tool can prevent the exchange ending.
        active = next(runs.iterdir())
        records = trace(active)
        assert [row["kind"] for row in records] == ["model_start", "model_response", "tool_call"]
        assert records[1]["reasoning_content"] == initial_reply["reasoning_content"]
        assert records[1]["reasoning_status"] == "provided"
        assert records[-1]["tool_call_id"] == "inspect-1"
        assert history(active)[-1] == {"role": "assistant", **initial_reply}
        assert not any(row["role"] == "tool" for row in history(active))
        invoked.append(True)
        return ToolResult("Visible tool observation.", metadata=metadata)

    final = json.dumps({"turn_id": "t1", "answer": {"finding": "observed"},
                        "citations": ["history"], "reasoning_summary": "A visible finding supports the answer."})

    class ObservingModel(FakeModel):
        last_finish_reason = None

        def complete(self, messages, tools=None):
            if self.requests:
                saved = trace(next(runs.iterdir()))
                assert [row["kind"] for row in saved[-2:]] == ["tool_result", "model_start"]
                assert saved[-2]["metadata"] == metadata
                assert messages[-1] == {"role": "tool", "tool_call_id": "inspect-1",
                                        "content": "Visible tool observation."}
                assert metadata["reasoning_content"] not in json.dumps(messages)
            self.last_finish_reason = "stop" if self.requests else "tool_calls"
            return super().complete(messages, tools)

    model = ObservingModel(initial_reply, {"role": "assistant", "content": final,
                                          "reasoning_content": "The returned observation supports the answer."})
    monkeypatch.setattr("ama.runner.load_tools", lambda *args, **kwargs: [Tool("inspect", "Inspect", {}, inspect)])
    run = execute(root, model, mode=mode, episode_ids=["ep"], runs_root=runs,
                  tools_path="fixture-tools.py", input_fn=lambda _: "/quit")
    records = trace(run)
    assert invoked == [True]
    assert [row["kind"] for row in records] == [
        "model_start", "model_response", "tool_call", "tool_result", "model_start", "model_response"]
    assert [row["sequence"] for row in records] == list(range(1, 7))
    assert [row["step"] for row in records] == [1, 1, 1, 1, 2, 2]
    assert all(row["episode_id"] == "ep" and row["turn_id"] == "t1" for row in records)
    assert all(datetime.fromisoformat(row["time"]).tzinfo is not None for row in records)
    assert records[-1]["finish_reason"] == "stop"
    assert records[-1]["content"] == final
    saved_history = history(run)
    assert [row["reasoning_content"] for row in saved_history if row["role"] == "assistant"] == [
        initial_reply["reasoning_content"], "The returned observation supports the answer."]
    assert metadata["reasoning_content"] not in json.dumps(saved_history)
    assert json.loads((run / "manifest.json").read_text())["trace_schema_version"] == 1

    output = capsys.readouterr().out
    positions = [output.index(marker) for marker in [
        "[reasoning step 1]", initial_reply["reasoning_content"], "[tool call] inspect",
        "[tool reasoning step 1] visual-expert", metadata["reasoning_content"],
        "[tool result] Visible tool observation.", "[reasoning step 2]", "[assistant]", final]]
    assert positions == sorted(positions)
    assert output.count("[assistant]") == 1


@pytest.mark.parametrize("failure,termination", [
    (ModelError("backend became unavailable"), "api_error"),
    (KeyboardInterrupt(), "interrupted"),
])
def test_failure_after_tool_preserves_prior_trace_and_raw_reasoning(tmp_path, monkeypatch, failure, termination):
    root = dataset(tmp_path)
    runs = tmp_path / "runs"
    initial_reply = tool_reply("Attempt the inspection before deciding.")
    observed_snapshot = []

    def failing_tool():
        active = next(runs.iterdir())
        assert trace(active)[-1]["kind"] == "tool_call"
        assert history(active)[-1]["reasoning_content"] == initial_reply["reasoning_content"]
        observed_snapshot.append(True)
        raise RuntimeError("inspection service failed")

    monkeypatch.setattr("ama.runner.load_tools", lambda *args, **kwargs: [
        Tool("inspect", "Inspect", {}, failing_tool)])
    model = FakeModel(initial_reply, failure)
    run = execute(root, model, mode="chat", episode_ids=["ep"], runs_root=runs,
                  tools_path="fixture-tools.py", input_fn=lambda _: pytest.fail("failed chat must not prompt"))
    records = trace(run)
    assert observed_snapshot == [True]
    assert [row["kind"] for row in records] == [
        "model_start", "model_response", "tool_call", "tool_result", "model_start", "agent_error"]
    assert records[1]["reasoning_content"] == initial_reply["reasoning_content"]
    assert records[3]["status"] == "error"
    assert "inspection service failed" in records[3]["content"]
    assert records[-1]["step"] == 2
    saved_history = history(run)
    assert saved_history[-2]["reasoning_content"] == initial_reply["reasoning_content"]
    assert saved_history[-1]["role"] == "tool"
    assert "inspection service failed" in saved_history[-1]["content"]
    assert json.loads((run / "manifest.json").read_text())["termination"] == termination


@pytest.mark.parametrize("reply,finish_reason,error", [
    (dict(tool_reply("Output budget exhausted before the tool call completed."), content="Partial text"),
     "length", "truncated"),
    ({"role": "assistant", "content": None, "reasoning_content": "Reasoning without an answer."},
     "stop", "reasoning alone"),
])
def test_truncated_or_reasoning_only_response_is_logged_without_executing_tools(
        tmp_path, monkeypatch, capsys, reply, finish_reason, error):
    root = dataset(tmp_path)
    model = FakeModel(reply)
    model.last_finish_reason = finish_reason
    monkeypatch.setattr("ama.runner.load_tools", lambda *args, **kwargs: [
        Tool("inspect", "Inspect", {}, lambda: pytest.fail("invalid model output executed a tool"))])
    run = execute(root, model, mode="chat", episode_ids=["ep"], runs_root=tmp_path / "runs",
                  tools_path="fixture-tools.py", input_fn=lambda _: pytest.fail("failed chat must not prompt"))
    records = trace(run)
    assert [row["kind"] for row in records] == ["model_start", "model_response", "agent_error"]
    assert records[1]["finish_reason"] == finish_reason
    assert records[1]["reasoning_content"] == reply["reasoning_content"]
    assert records[1]["reasoning_status"] == "provided"
    assert error in records[-1]["error"]
    assert history(run)[-1] == {"role": "assistant", **reply}
    assert not any(row["role"] == "tool" for row in history(run))
    assert json.loads((run / "manifest.json").read_text())["termination"] == "api_error"
    diagnostics = [json.loads(line) for line in (run / "diagnostics.jsonl").read_text().splitlines()]
    assert error in next(row for row in diagnostics if row["kind"] == "model_call")["error"]
    output = capsys.readouterr().out
    assert reply["reasoning_content"] in output and error in output
    assert "[tool call]" not in output
    if finish_reason == "length":
        assert "[assistant partial]" in output and reply["content"] in output


def test_absent_reasoning_is_explicit_and_not_fabricated(tmp_path, capsys):
    run = execute(dataset(tmp_path), FakeModel("Answer without supplied reasoning."), mode="chat",
                  episode_ids=["ep"], runs_root=tmp_path / "runs", input_fn=lambda _: "/quit")
    response = next(row for row in trace(run) if row["kind"] == "model_response")
    assert response["reasoning_status"] == "not_returned"
    assert response["reasoning_content"] is None
    assert "reasoning_content" not in history(run)[-1]
    output = capsys.readouterr().out
    assert "API 未返回 reasoning_content" in output
    assert "[assistant]\nAnswer without supplied reasoning." in output
