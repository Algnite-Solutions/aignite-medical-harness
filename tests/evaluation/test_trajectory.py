import json
from pathlib import Path

import pytest

from ama.concurrent_run import execute_concurrent
from ama.model import ModelError
from ama.recovery_run import RecoveryPolicy, execute_recovering
from ama.runner import execute
from ama.trajectory import TrajectoryReader
from tests.support.data import dataset, rows
from tests.support.fakes import FakeModel, call, calls, decision


def test_reader_maps_calls_not_tools_and_does_not_require_dataset(tmp_path):
    root = dataset(tmp_path)
    model = FakeModel(calls(call(id="a"), call(id="b")), calls(call(id="c")),
                      decision("t1", "yes"), decision("t2", "no"))
    run = execute(root, model, tools_path=Path("examples/tools.py"), runs_root=tmp_path / "runs")
    root.rename(tmp_path / "unmounted")
    trace, = TrajectoryReader(run).read()
    assert trace.episode_id == "ep"
    assert [(t.turn_index, t.observation_id, t.message_index, t.tool_call_ids) for t in trace.turns] == [
        (0, "t1", 2, ["a", "b"]), (1, "t1", 5, ["c"]), (2, "t1", 7, []), (3, "t2", 9, [])]
    assert [d.answer for d in trace.decisions] == ["yes", "no"]
    assert [m["tool_call_id"] for m in trace.messages if m["role"] == "tool"] == ["a", "b", "c"]
    assert [e["tool_call_id"] for e in trace.events if e["kind"] == "tool_call"] == ["a", "b", "c"]
    assert trace.metadata["observations"]["t2"]["termination"] == "completed"


def test_concurrent_split_preserves_manifest_order_and_failure(tmp_path):
    run = execute_concurrent(dataset(tmp_path, two=True), FakeModel(), concurrency=2,
                             runs_root=tmp_path / "runs", model_factory=lambda: FakeModel(ModelError("failed")))
    traces = TrajectoryReader(run).read()
    assert [t.episode_id for t in traces] == ["ep", "other"]
    for t in traces:
        assert not t.decisions and len(t.turns) == 1 and not t.turns[0].tool_call_ids
        assert t.turns[0].message_index == len(t.messages)
        assert t.metadata["observations"]["t2"]["termination"] == "not_executed"
        assert all(event["episode_id"] == t.episode_id for event in t.events)


def test_recovery_does_not_mix_attempts_even_if_run_moves(tmp_path):
    limited = ModelError("rate limited", http_status=429, rate_limit_headers={"retry-after": "0.002"})
    attempts = iter([FakeModel(calls(call(id="discard")), limited),
                     FakeModel(calls(call(id="keep")), decision(), decision("t2"))])
    run = execute_recovering(
        dataset(tmp_path), FakeModel(), runs_root=tmp_path / "runs", tools_path=Path("examples/tools.py"),
        policy=RecoveryPolicy(max_episode_attempts=2, cooldown_seconds=.001),
        max_run_seconds=5, model_factory=lambda: next(attempts))
    assert len(rows(run, "attempts.jsonl")) == 2
    moved = run.rename(tmp_path / "moved")
    trace, = TrajectoryReader(moved).read()
    assert [t.tool_call_ids for t in trace.turns] == [["keep"], [], []]
    assert [e["tool_call_id"] for e in trace.events if e["kind"] == "tool_call"] == ["keep"]
    assert len(trace.decisions) == 2


def test_legacy_decisions_readable_without_message_history(tmp_path):
    run = execute(dataset(tmp_path), FakeModel(decision(), decision("t2")), runs_root=tmp_path / "runs")
    (run / "diagnostics.jsonl").unlink()
    assert len(TrajectoryReader(run).read()[0].turns) == 2
    (run / "messages.json").unlink()
    trace, = TrajectoryReader(run).read()
    assert len(trace.decisions) == 2 and not trace.turns
    assert trace.metadata["has_messages"] is False


@pytest.mark.parametrize("corruption", ["duplicate", "unknown", "wrong_binding", "out_of_bounds", "null_range"])
def test_reader_rejects_corrupt_alignment(tmp_path, corruption):
    run = execute(dataset(tmp_path), FakeModel(decision(), decision("t2")), runs_root=tmp_path / "runs")
    records = rows(run)
    if corruption == "duplicate":
        records.append(records[0])
    elif corruption == "unknown":
        records[0]["episode_id"] = "other"
    elif corruption == "wrong_binding":
        records[0]["decision"]["turn_id"] = "t2"
    elif corruption == "null_range":
        records[0]["message_range"] = None
    else:
        records[0]["message_range"] = [0, 999]
    (run / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    with pytest.raises(ValueError):
        TrajectoryReader(run).read()
