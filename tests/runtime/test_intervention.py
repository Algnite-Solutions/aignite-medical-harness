import json
from types import SimpleNamespace

import pytest

from ama.intervention import intervene
from ama.model import ModelError
from ama.recorder import Recorder
from ama.tools import Tool, ToolResult
from ama.trajectory import Trajectory, TrajectoryReader


def answer(label="A", citations=("hpi",)):
    return {"role": "assistant", "content": json.dumps({
        "answer": label, "citations": citations, "reasoning_summary": "Synthetic evidence."})}


def calls(*ids):
    return {"role": "assistant", "tool_calls": [
        {"id": i, "type": "function", "function": {"name": "find", "arguments": "{}"}} for i in ids]}


class Replies:
    name, config, timeout = "test", {"model": "test"}, 10
    last_usage = {"total_tokens": 3}

    def __init__(self, *replies):
        self.replies, self.offers = iter(replies), []

    def complete(self, history, tools):
        self.offers.append(bool(tools))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def snapshot(tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(b"synthetic")
    return Trajectory(run_id="original", episode_id="case", messages=[
        {"role": "system", "content": "example"},
        {"role": "user", "content": "synthetic"},
        calls("old"), {"role": "tool", "tool_call_id": "old", "content": "hit"},
        {"role": "user", "content": [{"type": "image", "path": str(img)}]}, answer()],
        decisions=[{"turn_id": "t1", **json.loads(answer()["content"])}],
        events=[dict(kind="evidence_release", source="observation", evidence_ids=["hpi"]),
                dict(kind="evidence_release", source="tool", tool_call_id="old", evidence_ids=["img"]),
                dict(kind="model_call", message_index=2), dict(kind="model_call", message_index=5)],
        metadata={"observations": {"t1": dict(termination="completed", message_range=[1, 6],
                                              model_calls=2, usage={"total_tokens": 12})}}, turns=[])


def run(tmp_path, snapshot, model, budget=1, rounds=4):
    for event in snapshot.events:
        event.update(episode_id="case", turn_id="t1")
    recorder = Recorder(tmp_path, dataset=SimpleNamespace(folder=tmp_path), mode="run",
                        episodes=[SimpleNamespace(id="case", turns=[SimpleNamespace(id="t1")])],
                        model=model, max_calls=24)
    hits = []
    tool = Tool("find", "sample", {}, lambda: hits.append(1) or ToolResult("hit", evidence_ids=["lab"]))
    before = snapshot.model_dump()
    extra = intervene(snapshot, "One more look", model=model, tools=[tool], recorder=recorder,
                      tool_budget=budget, max_tool_rounds=rounds)
    assert snapshot.model_dump() == before
    trace, = TrajectoryReader(recorder.run_dir).read()
    assert trace.messages[:6] == snapshot.messages
    assert trace.messages[6]["content"] == "One more look"
    return trace, extra, hits


def test_parallel_limit_prefix_and_ama_roundtrip(tmp_path, snapshot):
    model = Replies(calls("one", "two"), answer("B", ["hpi", "img", "lab"]))
    trace, extra, hits = run(tmp_path, snapshot, model)
    assert model.offers == [True, False] and hits == [1]
    assert extra["model_calls"] == 2 and extra["tool_failures"] == 1
    assert trace.metadata["observations"]["t1"]["usage"]["total_tokens"] == 18
    assert [t.message_index for t in trace.turns] == [2, 5, 7, 10]
    assert trace.resolve_citations("t1") == {"hpi": [1], "img": [3], "lab": [8]}
    assert trace.decisions[0].answer == "B"
    other, _, _ = run(tmp_path, snapshot, Replies(answer("C")))
    assert len(other.messages) == 8 and other.decisions[0].answer == "C"


def test_round_cap_and_denial_even_if_model_ignores_tools(tmp_path, snapshot):
    model = Replies(calls("x"), calls("y"))
    trace, extra, hits = run(tmp_path, snapshot, model, budget=8, rounds=1)
    assert model.offers == [True, False] and hits == [1]
    assert not trace.decisions and extra["termination"] == "call_limit"


@pytest.mark.parametrize("reply,termination", [
    (ModelError("network"), "api_error"), (calls("old"), "api_error"),
    ({"content": "bad json"}, "invalid_decision")])
def test_failures_are_saved(tmp_path, snapshot, reply, termination):
    trace, extra, hits = run(tmp_path, snapshot, Replies(reply), budget=0)
    assert not hits and not trace.decisions and extra["termination"] == termination
    assert trace.metadata["observations"]["t1"]["termination"] == termination


@pytest.mark.parametrize("reply", [{"tool_calls": [{}]}, calls([]), {"tool_calls": "bad"}])
def test_malformed_calls_keep_the_agent_error_and_reply(tmp_path, snapshot, reply):
    trace, extra, hits = run(tmp_path, snapshot, Replies(reply))
    assert not hits and extra["termination"] == "api_error"
    assert trace.messages[-1]["tool_calls"] == reply["tool_calls"]


def test_incomplete_snapshot_or_bad_budget(tmp_path, snapshot):
    with pytest.raises(ValueError, match="budgets"):
        run(tmp_path, snapshot, Replies(), budget=-1)
    snapshot.messages.pop()
    with pytest.raises(ValueError, match="completed decision"):
        run(tmp_path, snapshot, Replies())


def test_zero_budget_no_tools_and_no_cost_from_old_calls(tmp_path, snapshot):
    model = Replies(answer("B", ["img"]))
    trace, extra, hits = run(tmp_path, snapshot, model, budget=0)
    assert not hits and model.offers == [False]
    assert extra["usage"]["total_tokens"] == 3
    assert trace.resolve_citations("t1") == {"img": [3]}


def test_unknown_tool_consumes_first_request(tmp_path, snapshot):
    batch = calls("unknown", "real")
    batch["tool_calls"][0]["function"]["name"] = "missing"
    trace, extra, hits = run(tmp_path, snapshot, Replies(batch, answer()))
    assert not hits and extra["tool_failures"] == 2
    assert trace.decisions[0].answer == "A"
