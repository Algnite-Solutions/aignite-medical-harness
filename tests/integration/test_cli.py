from tests.support.data import dataset, rows, messages, raw_reply
import json
from pathlib import Path

import pytest

from ama.cli import main, _eval_run
from ama.model import Model, ModelError
from ama.runner import execute, parse_decision
from ama.data import load_dataset
from ama.importers.rocov2 import ROCOv2Scorer
from tests.support.fakes import FakeModel, calls, call, decision
from tests.support.data import example, write_dataset










def test_run_context_isolation_and_no_hidden_reads(tmp_path, monkeypatch):
    root = dataset(tmp_path, two=True)
    original = Path.open
    def guarded(path, *args, **kwargs):
        if path.name in {"targets.jsonl", "eval.json", "provenance.jsonl"}:
            raise AssertionError(f"inference opened {path.name}")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded)
    model = FakeModel(decision(), decision("t2"), decision(), decision("t2"))
    path = execute(root, model, runs_root=tmp_path / "runs")
    assert len(rows(path)) == 4
    assert len(model.requests[0][0]) == 2
    assert len(model.requests[1][0]) == 4
    assert len(model.requests[2][0]) == 2
    assert "WBC" not in json.dumps(model.requests[0])
    assert "WBC" in json.dumps(model.requests[1])
    assert all(r["decision"]["answer"] is None for r in rows(path))
    histories = json.loads((path / "messages.json").read_text())
    assert set(histories) == {"ep", "other"}
    for index, episode_id in enumerate(histories):
        assert histories[episode_id][:-1] == model.requests[index * 2 + 1][0]
    for row in rows(path):
        start, end = row["message_range"]
        assert [m["role"] for m in histories[row["episode_id"]][start:end]] == ["user", "assistant"]
        assert "reply" not in row
    assert not (path / "events.jsonl").exists()


def test_chat_followups_next_and_unscorable_without_hidden_reads(tmp_path, monkeypatch, capsys):
    root = dataset(tmp_path)
    original = Path.open
    def guarded(path, *args, **kwargs):
        assert path.name not in {"targets.jsonl", "eval.json", "provenance.jsonl"}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded)
    inputs = iter(["why?", "/next", "/next", "explain again", "/quit"])
    model = FakeModel("first", "followup", "second", "explanation")
    path = execute(root, model, mode="chat", episode_ids=["ep"], runs_root=tmp_path / "runs",
                   input_fn=lambda _: next(inputs))
    assert len(model.requests) == 4
    assert "WBC" not in json.dumps(model.requests[1])
    assert "WBC" in json.dumps(model.requests[2])
    history = messages(path)
    assert [r["role"] for r in history] == ["system"] + ["user", "assistant"] * 4
    assert history[3]["content"] == "why?"
    assert history[7]["content"] == "explain again"
    output = capsys.readouterr().out
    assert "没有后续材料" in output
    assert output.count("[dataset] Observation") == 2
    assert output.count("[assistant]") == 4
    with pytest.raises(ValueError, match="探索"):
        _eval_run(path)
    assert not (path / "metrics.json").exists() and not (path / "decisions.jsonl").exists()


@pytest.mark.parametrize("reply", ["bad JSON", decision("wrong")])
def test_invalid_decision_no_repair_then_next_turn(tmp_path, reply):
    model = FakeModel(reply, decision("t2", answer="answer", citations=["hpi", "lab"]))
    path = execute(dataset(tmp_path), model, runs_root=tmp_path / "runs", output_contract_version=2)
    result = rows(path)
    assert result[0]["termination"] == "invalid_decision" and raw_reply(path, result[0]) == reply
    assert result[1]["termination"] == "completed"
    assert len(model.requests) == 2


def test_api_error_aborts_episode_but_continues_batch(tmp_path):
    model = FakeModel(ModelError("offline"), decision(), decision("t2"))
    root = dataset(tmp_path, two=True)
    path = execute(root, model, runs_root=tmp_path / "runs")
    assert [r["termination"] for r in rows(path)] == ["api_error", "not_executed", "completed", "completed"]
    assert len(model.requests[1][0]) == 2
    assert any(r["kind"] == "model_call" and r["error"] for r in rows(path, "diagnostics.jsonl"))
    assert _eval_run(path) == 0
    metrics = json.loads((path / "metrics.json").read_text())["scored"]
    assert metrics["aggregate"]["caption_token_recall"]["den"] == 4
    assert metrics["per_episode"]["ep"]["metadata"]["completion"]["den"] == 2
    assert (path / "metrics.json").exists()
    assert not (path / "report.md").exists()


def test_http_rate_metadata_is_kept_out_of_message_history(tmp_path):
    model = FakeModel(ModelError("model endpoint returned HTTP 429", http_status=429,
                                 rate_limit_headers={"retry-after": "30"}))
    path = execute(dataset(tmp_path), model, runs_root=tmp_path / "runs")
    calls = [r for r in rows(path, "diagnostics.jsonl") if r["kind"] == "model_call"]
    assert calls[0]["http_status"] == 429
    assert calls[0]["rate_limit_headers"] == {"retry-after": "30"}
    assert all("http_status" not in r for r in messages(path))


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), calls(call())])
def test_interrupt_and_call_limit_keep_history(tmp_path, failure):
    model = FakeModel(failure)
    path = execute(dataset(tmp_path), model, runs_root=tmp_path / "runs", max_calls=1)
    assert rows(path)[0]["termination"] in {"interrupted", "call_limit"}
    assert rows(path)[1]["termination"] == "not_executed"
    assert any(r["role"] == "user" for r in messages(path))
    if isinstance(failure, dict):
        assert any(r["role"] == "tool" for r in messages(path))


def test_missing_rows_still_scored(tmp_path):
    ds = load_dataset(dataset(tmp_path), with_targets=True)
    result = ROCOv2Scorer().score(ds, {})
    assert result.aggregate["caption_token_recall"].model_dump() == {"num": 0, "den": 2, "value": 0}
    assert result.per_episode["ep"].metadata["completion"].den == 2


def test_cli_instruction_override_selection_and_tools(tmp_path, monkeypatch):
    root = dataset(tmp_path, two=True)
    instruction = tmp_path / "task.txt"
    instruction.write_text("REPLACEMENT")
    model = FakeModel(calls(call()), decision(), decision("t2"))
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    assert main(["run", str(root), "--model", "test", "--episode", "other", "--tools", "examples/tools.py",
                 "--instruction-file", str(instruction), "--runs-root", str(tmp_path / "runs")]) == 0
    path = next((tmp_path / "runs").iterdir())
    manifest = json.loads((path / "manifest.json").read_text())
    assert manifest["episode_ids"] == ["other"]
    assert messages(path, "other")[0]["content"].startswith("REPLACEMENT\n")
    assert manifest["tools"] == str(Path("examples/tools.py").resolve())
    assert model.requests[0][1][0]["function"]["name"] == "add"
    assert main(["eval", str(path)]) == 0


def test_chat_cli_requires_episode_and_records_eof(tmp_path, monkeypatch):
    root = dataset(tmp_path)
    model = FakeModel("natural answer")
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    monkeypatch.setattr("builtins.input", lambda _: (_ for _ in ()).throw(EOFError()))
    with pytest.raises(SystemExit):
        main(["chat", str(root), "--model", "test"])
    assert main(["chat", str(root), "--episode", "ep", "--model", "test", "--runs-root", str(tmp_path / "runs")]) == 0
    path = next((tmp_path / "runs").iterdir())
    assert main(["eval", str(path)]) == 1


def test_eval_accepts_whitespace_changes_without_hashes(tmp_path):
    root = dataset(tmp_path)
    path = execute(root, FakeModel(decision(), decision("t2")), runs_root=tmp_path / "runs")
    with (root / "episodes.jsonl").open("a") as stream:
        stream.write("\n")
    assert _eval_run(path) == 0
    assert "dataset_sha256" not in json.loads((path / "manifest.json").read_text())
    assert "prompt_sha256" in json.loads((path / "manifest.json").read_text())["output_protocol"]
    assert "sha256" not in (path / "metrics.json").read_text()


def test_legacy_manifest_and_decisions_remain_evaluable(tmp_path):
    path = execute(dataset(tmp_path), FakeModel(decision(), decision("t2")),
                   runs_root=tmp_path / "runs")
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("log_schema_version")
    manifest["dataset_sha256"] = {"dataset.json": "legacy fingerprint"}
    manifest_path.write_text(json.dumps(manifest))
    records = rows(path)
    for row in records:
        row["reply"] = raw_reply(path, row)
        row.pop("message_range")
    (path / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    (path / "messages.json").unlink()
    assert _eval_run(path) == 0


def test_eval_still_rejects_changed_turns(tmp_path):
    path = execute(dataset(tmp_path), FakeModel(decision(), decision("t2")),
                   runs_root=tmp_path / "runs")
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["expected_turns"]["ep"].append("t3")
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="expected turns"):
        _eval_run(path)


def test_atomic_json_failure_preserves_previous_snapshot(tmp_path, monkeypatch):
    from ama.recorder import write_json

    path = tmp_path / "messages.json"
    write_json(path, {"ep": [{"role": "user", "content": "saved"}]})
    previous = path.read_bytes()
    replace = Path.replace

    def fail_replace(source, target):
        if target == path:
            raise OSError("replacement failed")
        return replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        write_json(path, {"ep": []})
    assert path.read_bytes() == previous
    assert not path.with_name("messages.json.tmp").exists()


def test_interrupt_does_not_start_later_episodes(tmp_path):
    model = FakeModel(KeyboardInterrupt())
    path = execute(dataset(tmp_path, two=True), model, runs_root=tmp_path / "runs")
    assert len(model.requests) == 1
    assert len(rows(path)) == 4
    assert [r["termination"] for r in rows(path)] == ["interrupted"] + ["not_executed"] * 3
    assert json.loads((path / "manifest.json").read_text())["termination"] == "interrupted"


def test_chat_interrupt_while_waiting_preserves_answer(tmp_path):
    def stop(_):
        raise KeyboardInterrupt()
    path = execute(dataset(tmp_path), FakeModel("answer"), mode="chat", episode_ids=["ep"],
                   runs_root=tmp_path / "runs", input_fn=stop)
    assert json.loads((path / "manifest.json").read_text())["termination"] == "interrupted"
    assert any(r.get("content") == "answer" for r in messages(path))


def test_tool_image_source_and_log_has_no_base64(tmp_path, capsys):
    root = dataset(tmp_path)
    scan = tmp_path / "scan.png"
    scan.write_bytes(b"fixture")
    tools = tmp_path / "tools.py"
    tools.write_text('from ama.tools import Tool, ToolResult\n'
                     f'TOOLS = [Tool("scan", "scan", {{}}, lambda: ToolResult("scan", [{str(scan)!r}]))]\n')
    model = FakeModel(calls(call("scan", "{}", "image-call")), "seen")
    path = execute(root, model, mode="chat", episode_ids=["ep"], tools_path=tools,
                   runs_root=tmp_path / "runs", input_fn=lambda _: "/quit")
    assert json.loads((path / "manifest.json").read_text())["log_schema_version"] == 3
    history = messages(path)
    assert [r["role"] for r in history] == ["system", "user", "assistant", "tool", "user", "assistant"]
    assert history[3]["tool_call_id"] == "image-call"
    assert history[2]["tool_calls"][0]["function"]["name"] == "scan"
    assert all("kind" not in row and "message" not in row for row in history)
    assert "base64" not in (path / "messages.json").read_text()
    output = capsys.readouterr().out
    assert "[tool call] scan {}" in output
    assert "[tool result] scan" in output
    assert output.count("[model] waiting for response...") == 2
    assert output.index("[tool call]") < output.index("[assistant]")


def test_abstain_and_extra_fields():
    assert parse_decision(decision(), "t1", set())["answer"] is None
    with pytest.raises(ValueError, match="abstention"):
        parse_decision(decision(citations=["seen"]), "t1", {"seen"})
    payload = json.loads(decision())
    payload["state"] = "old field"
    with pytest.raises(ValueError):
        parse_decision(json.dumps(payload), "t1", set())


def test_run_accepts_returned_tool_evidence_and_retains_raw_reply(tmp_path):
    root = dataset(tmp_path)
    tools = tmp_path / "tools.py"
    tools.write_text('from ama.tools import Tool, ToolResult\n'
                     'TOOLS = [Tool("lab", "lab", {"type":"object"}, '
                     'lambda: ToolResult("12", evidence_ids=["lab-1"]))]\n')
    raw = "Analysis first.\n" + decision(answer={"diagnosis": "pancreatitis"},
                                          citations=["hpi", "lab-1"])
    model = FakeModel(calls(call("lab", "{}")), raw, decision("t2"))
    run = execute(root, model, tools_path=tools, runs_root=tmp_path / "runs")
    first = rows(run)[0]
    assert raw_reply(run, first) == raw
    assert first["decision"]["citations"] == ["hpi", "lab-1"]
    assert first["output_validation"]["format"] == "embedded"
    assert first["termination"] == "completed"


def test_bad_visible_data_rejected_before_inference(tmp_path):
    root = dataset(tmp_path)
    (root / "episodes.jsonl").write_text(json.dumps({"id": "ep", "turns": [
        {"id": "t1", "evidence": [{"id": "x", "file": "../outside.txt"}]}]}) + "\n")
    model = FakeModel()
    with pytest.raises(ValueError, match="unsafe"):
        execute(root, model, runs_root=tmp_path / "runs")
    assert model.requests == []


@pytest.mark.parametrize("scorer, rules, target, hit, miss, metric, partial_f1", [
    ("open_qa", {}, {"answer": "left lung"}, "Left lung.", "lung", "exact_match", 2 / 3),
    ("open_qa", {}, {"answer": "HER2+"}, "her2 +.", "HER2 −", "exact_match", 0),
    ("open_qa", {}, {"answer": "right sided"}, "right-sided", "left-sided", "exact_match", 0.5),
    ("open_qa", {}, {"answer": "well defined"}, "well-defined", "ill-defined", "exact_match", 0.5),
    ("open_qa", {}, {"answer": "5-10"}, "5 - 10", "5 - 11", "exact_match", 0),
    ("open_qa", {}, {"answer": "0.5-1.5"}, "0.5 – 1.5", "0.5-1.6", "exact_match", 0),
    ("open_qa", {}, {"answer": "≤-5"}, "<= − 5", "≤ 5", "exact_match", 0),
    ("open_qa", {}, {"answer": "<5"}, "< 5.", "> 5", "exact_match", 0),
    ("open_qa", {}, {"answer": ">5"}, "＞5", "<5", "exact_match", 0),
    ("open_qa", {}, {"answer": "≠5"}, "!= 5", "=5", "exact_match", 0),
    ("closed_qa_choice", {}, {"options": ["A", "B"], "answer": {"choice": "B"}},
     {"choice": "B"}, "A", "accuracy", None),
    ("classification_top1", {"labels": ["clear", "opacity"]}, {"answer": {"label": "opacity"}},
     {"label": "opacity"}, "clear", "accuracy", None),
    ("classification_top1", {"labels": ["clear", "opacity"]}, {"answer": {"label": "opacity"}},
     {"label": "opacity"}, {"wrong_key": "opacity"}, "accuracy", None),
    ("classification_top1", {"labels": ["clear", "opacity"]}, {"answer": {"label": "opacity"}},
     {"label": "opacity"}, {"label": "opacity", "extra": 1}, "accuracy", None),
    ("classification_top1", {"labels": ["clear", "opacity"]}, {"answer": {"label": "opacity"}},
     {"label": "opacity"}, {"label": 123}, "accuracy", None),
])
def test_shared_task_metrics_from_eval_json(tmp_path, scorer, rules, target, hit, miss, metric, partial_f1):
    ids = ["correct", "incorrect", "failed", "missing"]
    episodes = [{"id": eid, "turns": [{"id": "t1", "evidence": []}]} for eid in ids]
    write_dataset(tmp_path, episodes, [{"id": eid, "turns": {"t1": target}} for eid in ids])
    (tmp_path / "eval.json").write_text(json.dumps({"scorer": scorer, "rules": rules}))
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "mode": "run", "run_id": "fixture", "model": "fixture", "dataset_dir": str(tmp_path),
        "episode_ids": ids, "expected_turns": {eid: ["t1"] for eid in ids}, "output_contract_version": 3,
    }))
    submitted = [
        {"episode_id": eid, "turn_id": "t1", "decision": {"answer": answer}, "termination": termination}
        for eid, answer, termination in [("correct", hit, "completed"), ("incorrect", miss, "completed"),
                                         ("failed", hit, "api_error")]
    ]
    (run / "decisions.jsonl").write_text("\n".join(json.dumps(row) for row in submitted))
    assert main(["eval", str(run)]) == 0
    result = json.loads((run / "metrics.json").read_text())["scored"]
    assert result["scorer"] == scorer
    assert result["aggregate"][metric] == {"num": 1, "den": 4, "value": 0.25}
    if partial_f1 is not None:
        assert result["aggregate"]["token_f1"]["value"] == pytest.approx((1 + partial_f1) / 4)
    if scorer == "classification_top1":
        assert result["per_episode"]["correct"]["turns"][0]["metadata"]["answer_is_object"] is True
        assert result["per_episode"]["incorrect"]["turns"][0]["metadata"]["answer_is_object"] is False
        assert result["aggregate"]["answer_object_format"]["num"] == 2


def test_open_qa_accepts_custom_evaluator(tmp_path):
    from ama.data import load_dataset
    from ama.evaluation import BaseEvaluator, EvaluationResult, OpenQAScorer, RateMetric, TokenF1Evaluator

    class SubstringJudge(BaseEvaluator):
        name = "substring"

        def evaluate(self, prediction: str, reference: str, **context) -> EvaluationResult:
            return EvaluationResult(score=float(reference in prediction), valid_answer=bool(prediction))

    scorer = OpenQAScorer()
    judge = SubstringJudge()
    episodes = [{"id": "ep1", "turns": [{"id": "t1", "evidence": []}]}]
    write_dataset(tmp_path, episodes, [{"id": "ep1", "turns": {"t1": {"answer": "pneumonia"}}}])
    (tmp_path / "eval.json").write_text(json.dumps({"scorer": "open_qa", "rules": {}}))
    ds = load_dataset(tmp_path, with_targets=True)
    decisions = {"ep1": [{"turn_id": "t1", "decision": {"answer": "acute pneumonia"}, "termination": "completed"}]}
    evaluators = {"token_f1": TokenF1Evaluator(), judge.name: judge}
    with pytest.raises(ValueError, match="primary_metric"):
        scorer.score(ds, decisions, evaluators=evaluators)
    result = scorer.score(ds, decisions, evaluators=evaluators, primary_metric=judge.name)
    assert result.scorer == "open_qa"
    assert result.primary_metric == judge.name
    turn = result.per_episode["ep1"].turns[0]
    assert turn.primary_score == turn.metrics[judge.name] == 1.0
    assert result.aggregate[judge.name] == RateMetric(num=1.0, den=1)


def test_unscored_run_reports_diagnostics_without_a_primary_score(tmp_path):
    from ama.evaluation import LLMJudge

    root = dataset(tmp_path)
    (root / "eval.json").write_text('{"scorer":"unscored"}')
    run = execute(root, FakeModel(decision(), decision("t2")), runs_root=tmp_path / "runs")
    assert _eval_run(run) == 0
    result = json.loads((run / "metrics.json").read_text())["scored"]
    assert result["scorer"] == "unscored"
    assert "primary_metric" not in result
    assert set(result["aggregate"]) == {"output_quality"}
    assert result["per_episode"]["ep"]["completion"] == {"num": 2, "den": 2, "value": 1}
    with pytest.raises(ValueError, match="does not support --judge-model"):
        _eval_run(run, judge=LLMJudge(FakeModel()))
    with pytest.raises(ValueError, match="unknown scorer"):
        _eval_run(run, scorer_override="unknown")
