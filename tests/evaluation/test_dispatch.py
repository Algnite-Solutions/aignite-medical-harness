import json
from pathlib import Path

import pytest

from ama.cli import main
from ama.evaluation.dispatch import DIMENSIONS, evaluate_run
from ama.evaluation.schemas import EvaluationConfig, EvaluationResult
from ama.model import Model, ModelError
from ama.runner import execute
from tests.support.data import dataset, rows
from tests.support.fakes import FakeModel, decision


def mixed_dataset(tmp_path):
    data = dataset(tmp_path)
    (data / "eval.json").write_text(json.dumps({
        "answer": {"enabled": True, "judge_model": "demo", "judge_prompt": "rubric"}
    }))
    (data / "targets.jsonl").write_text(json.dumps({"id": "ep", "turns": {
        "t1": {"answer": "Yes", "evaluator": "classification", "labels": ["Yes", "No"]},
        "t2": {"answer": "diagnosis", "evaluator": "open_qa"},
    }}) + "\n")
    return data


def run_mixed(tmp_path, *answers):
    return execute(mixed_dataset(tmp_path), FakeModel(*answers), runs_root=tmp_path / "runs")


def read(path):
    return json.loads(path.read_text())


def test_two_assessments_one_run_and_mixed_questions(tmp_path, monkeypatch):
    run = run_mixed(tmp_path, decision("t1", "yes"), decision("t2", "diagnosis"))
    original = {p: p.read_bytes() for p in run.iterdir() if p.is_file()}
    judge = FakeModel('{"verdict":"partial","reason":"test"}', '{"verdict":"correct"}')
    judge.config = {"model": "test-only", "api_key_env": "PRIVATE", "base_url": "PRIVATE"}
    calls = []

    def load(alias, config, *, timeout):
        calls.append((alias, config, timeout))
        return judge

    monkeypatch.setattr(Model, "from_config", load)
    argv = ["eval", str(run), "--config", "registry.json", "--timeout", "7"]
    assert main(argv + ["--dimension", "all"]) == 0
    first, = (run / "evaluations").iterdir()
    assert not (run / "metrics.json").exists()
    result = [EvaluationResult.model_validate(r) for r in rows(first, "results.jsonl")]
    assert [(r.evaluator, r.observation_id, r.turn_index, r.score) for r in result] == [
        ("classification", "t1", 0, 1), ("open_qa", "t2", 1, 0.5)]
    report = read(first / "metrics.json")
    assert list(report["dimensions"]) == ["answer"]
    metrics = report["dimensions"]["answer"]["aggregate"]
    assert metrics["classification"]["accuracy"] == {"num": 1, "den": 1, "value": 1}
    assert metrics["open_qa"]["verdict_counts"] == {"partial": 1}
    assert metrics["open_qa"]["score"]["value"] == .5
    assert metrics["open_qa"]["strict_accuracy"]["value"] == 0
    assert metrics["open_qa"]["judge_prompt"] == "rubric"
    assert report["output_quality"]["recoverable_answer"]["den"] == 2
    config = read(first / "config.json")
    assert config["judge"]["prompt"] == "rubric"
    assert "PRIVATE" not in json.dumps(config)
    original_first = {p: p.read_bytes() for p in first.iterdir()}

    override = tmp_path / "override.json"
    override.write_text('{"answer":{"enabled":true,"judge_model":"alternate"}}')
    assert main(argv + ["--dimension", "answer", "--eval-config", str(override)]) == 0
    second, = set((run / "evaluations").iterdir()) - {first}
    other = read(second / "metrics.json")
    assert other["evaluation_id"] == second.name != first.name
    assert other["run_id"] == report["run_id"]
    metrics = other["dimensions"]["answer"]["aggregate"]["open_qa"]
    assert metrics["score"]["value"] == metrics["strict_accuracy"]["value"] == 1
    assert metrics["judge_prompt"] == "rubric"
    assert rows(second, "results.jsonl")[1]["metadata"]["verdict"] == "correct"
    assert read(second / "config.json")["judge"]["prompt_sha256"] == config["judge"]["prompt_sha256"]
    assert all(p.read_bytes() == content for p, content in (original | original_first).items())
    assert calls == [(model, Path("registry.json"), 7) for model in ("demo", "alternate")]
    # Even an exact free-text answer is independently judged, using only this question.
    assert len(judge.requests) == 2
    for history, tools in judge.requests:
        assert len(history) == 2 and tools is None
        payload = json.loads(history[1]["content"])
        assert json.loads(payload.pop("candidate_answer")) == {"diagnosis": "diagnosis", "reasoning_summary": ""}
        assert payload == {"question": "Labs", "reference_answer": "diagnosis"}


def test_confidence_entry_works_with_unmounted_dataset(tmp_path, monkeypatch):
    run = run_mixed(tmp_path, decision(), decision("t2"))
    (tmp_path / "data").rename(tmp_path / "unmounted")
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: pytest.fail("unexpected Judge"))
    assert main(["eval", str(run), "--dimension", "confidence"]) == 1
    out, = (run / "evaluations").iterdir()
    assert read(out / "metrics.json")["dimensions"] == {"confidence": {"status": "not_implemented"}}
    assert rows(out, "results.jsonl") == []


def test_all_shares_the_same_trace_and_reports_reserved_dimensions(tmp_path, monkeypatch):
    first = dict(json.loads(decision("t1", "yes")), reasoning_summary="Reported pain.")
    run = run_mixed(tmp_path, json.dumps(first), decision("t2", ""))
    seen = []

    for name, cls in DIMENSIONS.items():
        def capture(self, trajectory, evaluate=cls.evaluate):
            seen.append(trajectory)
            return evaluate(self, trajectory)
        monkeypatch.setattr(cls, "evaluate", capture)
    answer_judge = FakeModel()

    class StructuredJudge(FakeModel):
        def complete(self, history, *, response_format):
            assert response_format["json_schema"]["strict"]
            return super().complete(history)

    grounding_judge = StructuredJudge('{"reason":"supported by E1","verdict":"supported"}')
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: answer_judge)
    cfg = EvaluationConfig(answer={"enabled": True, "judge_model": "demo"},
                           grounding={"enabled": True, "judge_model": "demo"},
                           confidence={"enabled": True})
    output = evaluate_run(run, cfg, judge_models={"grounding": grounding_judge})
    assert len(seen) == 3 and seen[0] is seen[1] is seen[2]
    report = read(output / "metrics.json")
    assert report["status"] == "incomplete"
    assert report["dimensions"]["answer"]["status"] == "completed"
    # A flat answer rubric cannot be treated as a set of atomic grounding verdicts.
    assert report["dimensions"]["grounding"]["status"] == "incomplete"
    assert report["dimensions"]["confidence"] == {"status": "not_implemented"}
    assert [r["score"] for r in rows(output, "results.jsonl")] == [1, 0, None, None]
    assert report["dimensions"]["answer"]["aggregate"]["open_qa"]["strict_accuracy"] == {
        "num": 0, "den": 1, "value": 0}
    assert not answer_judge.requests
    assert len(grounding_judge.requests) == 1


@pytest.mark.parametrize("outputs", [("garbled", "truncated"), (ModelError("PRIVATE"),)])
def test_judge_failure_is_unscored_and_incomplete(tmp_path, monkeypatch, outputs):
    run = run_mixed(tmp_path, decision("t1", "no"), decision("t2", "candidate"))
    judge = FakeModel(*outputs)
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: judge)
    assert main(["eval", str(run)]) == 1
    out, = (run / "evaluations").iterdir()
    report = read(out / "metrics.json")["dimensions"]["answer"]
    assert report["status"] == "incomplete"
    metrics = report["aggregate"]["open_qa"]
    assert metrics["judge_errors"] == 1 and metrics["judge_parse_rate"]["value"] == 0
    assert metrics["coverage"]["value"] == 0 and metrics["score"]["value"] is None
    assert metrics["strict_accuracy"]["value"] is None
    answer = rows(out, "results.jsonl")[1]
    assert answer["score"] is None and "judge_error" in answer["metadata"]
    assert "PRIVATE" not in json.dumps(answer)


def test_unexecuted_observations_stay_in_the_denominator(tmp_path, monkeypatch):
    run = run_mixed(tmp_path, ModelError("interrupted"))
    first = rows(run)[0]
    (run / "decisions.jsonl").write_text(json.dumps(first) + "\n")
    judge = FakeModel()
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: judge)
    assert main(["eval", str(run), "--dimension", "answer"]) == 0
    out, = (run / "evaluations").iterdir()
    result = rows(out, "results.jsonl")
    assert [(r["metadata"]["termination"], r["score"]) for r in result] == [
        ("api_error", 0), ("not_executed", 0)]
    assert all(not r["metrics"]["submitted"] for r in result)
    assert not judge.requests


@pytest.mark.parametrize("error", ["duplicate", "missing", "unsupported", "labels", "extra", "judge"])
def test_reject_bad_targets_before_any_model_calls(tmp_path, monkeypatch, error):
    run = run_mixed(tmp_path, decision(), decision("t2"))
    data = tmp_path / "data"
    target = data / "targets.jsonl"
    entry = read(target)
    if error == "missing":
        del entry["turns"]["t2"]
    elif error == "unsupported":
        entry["turns"]["t2"]["evaluator"] = "keyword"
    elif error == "labels":
        entry["turns"]["t2"]["labels"] = ["a", "b"]
    elif error == "extra":
        entry["turns"]["unknown"] = entry["turns"]["t2"]
    elif error == "judge":
        (data / "eval.json").write_text('{"answer":{"enabled":true}}')
    target.write_text((json.dumps(entry) + "\n") * (2 if error == "duplicate" else 1))
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: pytest.fail("invalid data"))
    assert main(["eval", str(run)]) == 1
    assert not (run / "evaluations").exists()
