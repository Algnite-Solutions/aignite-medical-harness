"""Post-hoc measurement on synthetic AMA records, without datasets or services."""
import json
import math
from pathlib import Path

import pytest

from ama.cli import main
from ama.evaluation import BaseEvaluation, ConfidenceEvaluation, EvaluationResult
from ama.evaluation.confidence import prompts
from ama.evaluation.confidence.checkpoints import iter_checkpoints
from ama.evaluation.confidence.estimators import LogitPSufficient, VerbalizedTop1
from ama.evaluation.dispatch import evaluate_run
from ama.evaluation.schemas import EvaluationConfig
from ama.model import Model, ModelError
from ama.runner import execute
from ama.trajectory import TrajectoryReader
from tests.support.data import dataset, rows
from tests.support.fakes import FakeModel, call, calls, decision

TOP1 = '[{"diagnosis":"independent","probability":0.75}]'
VOTES = list("ABBAAAAAAA")
LOGIT = {"content": "B", "logprobs": [
    {"token": "B", "logprob": math.log(.6), "top_logprobs": [
        {"token": "B", "logprob": math.log(.6)}, {"token": "A", "logprob": math.log(.3)}]}]}


class ProbeModel(FakeModel):
    def __init__(self, *replies, count=None):
        super().__init__(*replies)
        self.config = {**FakeModel.config, "temperature": .4, "api_key_env": "PRIVATE"}
        if count:
            self.config["max_top_logprobs"] = count
        self.options = []

    def complete(self, history, tools=None, **options):
        self.options.append(options)
        return super().complete(history, tools)


@pytest.fixture
def run(tmp_path):
    return execute(dataset(tmp_path), FakeModel(decision("t1", "original"), decision("t2", "final")),
                   runs_root=tmp_path / "runs")


def test_cli_reuses_run_model_without_dataset_or_judge(run, monkeypatch):
    original = {path: path.read_bytes() for path in run.iterdir() if path.is_file()}
    (run.parents[1] / "data").rename(run.parents[1] / "unmounted")
    model = ProbeModel("first", *VOTES, TOP1, "second", *VOTES, TOP1)

    def load(alias, registry, *, timeout):
        assert (alias, registry, timeout) == ("test-model", Path("custom.json"), 9)
        return model

    monkeypatch.setattr(Model, "from_config", load)
    assert main(["eval", str(run), "--dimension", "confidence", "--config", "custom.json", "--timeout", "9"]) == 0
    out, = (run / "evaluations").iterdir()
    results = [EvaluationResult.model_validate(row) for row in rows(out, "results.jsonl")]
    assert [(r.observation_id, r.turn_index, r.evaluator, r.score) for r in results] == [
        ("t1", 0, "consistency_p_sufficient", .8), ("t1", 0, "verbalized_top1", .75),
        ("t2", 1, "consistency_p_sufficient", .8), ("t2", 1, "verbalized_top1", .75)]
    assert [r.metadata["diagnosis"] for r in results] == ["first", "independent", "second", "independent"]
    assert results[0].metadata["votes"] == VOTES
    assert len(model.requests) == 24
    assert "WBC 14" not in str(model.requests[:12]) and "WBC 14" in str(model.requests[12:])
    assert all(s not in str(model.requests) for s in ("original", "final", "reference_answer", "TASK:"))
    assert all("top_logprobs" not in options for options in model.options)
    snapshot = json.loads((out / "config.json").read_text())["judges"]["confidence"]
    assert snapshot["skipped_estimators"] == {"logit_p_sufficient": "logprobs_not_declared"}
    assert "PRIVATE" not in str(snapshot)
    assert all(path.read_bytes() == content for path, content in original.items())


def test_changed_model_alias_fails_before_replaying_evidence(run, monkeypatch):
    model = ProbeModel()
    model.config["model"] = "replacement"
    monkeypatch.setattr(Model, "from_config", lambda *args, **kwargs: model)
    with pytest.raises(ValueError, match="recorded model"):
        evaluate_run(run, EvaluationConfig(), dimension="confidence")
    assert not model.requests


def test_responses_can_run_both_methods_without_temperature(run):
    trace, = TrajectoryReader(run).read()
    model = ProbeModel(*(["candidate", LOGIT, *VOTES, TOP1] * 2), count=2)
    model.config = {"model": "fixture", "api": "responses", "max_top_logprobs": 2}
    results = ConfidenceEvaluation(model=model).evaluate(trace)
    assert [r.score for r in results] == [pytest.approx(.3), .8, .75] * 2
    assert [options for options in model.options if options] == [{"top_logprobs": 2}] * 2


def test_paired_questions_and_independent_top1_at_every_tool_batch(tmp_path):
    agent = FakeModel(calls(call("list_imaging", "{}", id="a")),
                      calls(call("physical_examination", "{}", id="b"), call("laboratory_results", "{}", id="c")),
                      decision("t1", "original"))
    run = execute("datasets/mimic_cdm_demo/open_qa", agent, episode_ids=["1"],
                  tools_path=Path("src/ama/importers/mimic_cdm_tools.py"), runs_root=tmp_path)
    trace, = TrajectoryReader(run).read()
    before = trace.model_dump()
    model = ProbeModel(*(reply for i in range(3) for reply in [f"candidate-{i}", LOGIT, *VOTES, TOP1]), count=2)
    evaluation = ConfidenceEvaluation(model=model)
    assert isinstance(evaluation, BaseEvaluation)
    results = evaluation.evaluate(trace)
    assert trace.model_dump() == before
    assert len(model.requests) == 39 and len(results) == 9
    assert model.config["temperature"] == .4
    assert all(tools is None and len(history) == 2 for history, tools in model.requests)
    for index, expected_sources in enumerate([
        ["observation"], ["observation", "list_imaging"],
        ["observation", "list_imaging", "physical_examination", "laboratory_results"],
    ]):
        batch = model.requests[index * 13:(index + 1) * 13]
        options = model.options[index * 13:(index + 1) * 13]
        assert options == [{"temperature": 0}, {"temperature": 0, "top_logprobs": 2},
                           *([{"temperature": 1}] * 10), {"temperature": 0}]
        assert batch[1:12] == [batch[1]] * 11
        questions = [history[1]["content"] for history, _ in batch]
        assert questions[0].endswith(prompts.DIAGNOSIS) and questions[1].endswith(prompts.SUFFICIENT)
        assert f"candidate-{index}" in questions[1]
        assert "candidate-" not in questions[-1] and questions[-1].endswith(prompts.VERBALIZED_TOP1)
        for history, _ in batch:
            data = json.loads(history[1]["content"].split("\n\n", 1)[0])
            assert [row["source"] for row in data["case_record"]] == expected_sources
        logit, consistency, top = results[index * 3:index * 3 + 3]
        assert logit.turn_index == consistency.turn_index == top.turn_index == index
        assert logit.metadata["diagnosis"] == consistency.metadata["diagnosis"] == f"candidate-{index}"
        assert logit.evaluator == "logit_p_sufficient" and logit.score == pytest.approx(.3)
        assert consistency.score == .8 and top.score == .75


def test_bad_logit_and_vote_do_not_block_other_measurements(run):
    model = ProbeModel("first", ModelError("PRIVATE"), *VOTES, TOP1,
                       "second", LOGIT, *VOTES[:-1], "garbled", TOP1, count=2)
    out = evaluate_run(run, EvaluationConfig(), dimension="confidence", judge_models={"confidence": model})
    report = json.loads((out / "metrics.json").read_text())["dimensions"]["confidence"]
    results = rows(out, "results.jsonl")
    assert "PRIVATE" not in str(results)
    assert report["status"] == "incomplete"
    assert results[0]["metadata"]["error"] == "request_failed"
    assert [row["score"] for row in results] == [None, .8, .75, pytest.approx(.3), None, .75]
    assert results[4]["metrics"]["valid_votes"] == 9
    assert report["aggregate"]["logit_p_sufficient"]["coverage"] == {"num": 1, "den": 2, "value": .5}
    assert report["aggregate"]["verbalized_top1"]["coverage"]["value"] == 1


def test_failed_diagnosis_still_runs_top1_and_missing_history_stays_visible(run):
    trace, = TrajectoryReader(run).read()
    model = ProbeModel(ModelError("failure"), TOP1, " ", TOP1, count=2)
    evaluation = ConfidenceEvaluation(model=model)
    assert [r.score for r in evaluation.evaluate(trace)] == [None, None, .75] * 2
    (run / "messages.json").unlink()
    legacy, = TrajectoryReader(run).read()
    results = evaluation.evaluate(legacy)
    assert len(results) == 6 and all(r.metadata["error"] == "missing_history" for r in results)
    assert len(model.requests) == 4


def test_retry_positions_collapse_and_unexecuted_observation_has_no_request(run):
    trace, = TrajectoryReader(run).read()
    trace.turns[1].observation_id = "t1"
    trace.turns[1].message_index = trace.turns[0].message_index
    trace.metadata["observations"]["t2"]["termination"] = "not_executed"
    first, second = iter_checkpoints(trace)
    assert first.turn_index == 1 and first.error is None
    assert second.turn_index is None and second.error == "not_executed"
    trace.messages[1]["content"].append({"type": "image", "path": "unmounted.jpg"})
    assert next(iter_checkpoints(trace)).error == "unsupported_content"


@pytest.mark.parametrize("text,tokens,expected", [
    ("A", [{"token": "A", "logprob": 0}], 1),
    ("A", [{"token": "A", "logprob": -9999}], None),
    ("A", [{"token": "A", "logprob": True}], None),
    ("A", [{"token": "<end>", "logprob": 0}], None),
    ("A", None, None),
    ("A", [], None),
    ("B", [{"token": "B", "logprob": -.3}], None),
    ("A or B", LOGIT["logprobs"], None),
])
def test_logit_requires_valid_aligned_answer_tokens(text, tokens, expected):
    model = ProbeModel({"content": text, "logprobs": tokens}, count=2)
    assert LogitPSufficient(model).evaluate([], "candidate").score == expected


@pytest.mark.parametrize("delimited,expected", [(True, .3), (False, None)])
def test_logit_aligns_answer_after_verified_reasoning_segment(delimited, expected):
    answer = LOGIT["logprobs"][0]
    tokens = [{"token": " A"}, {"token": "</think>" if delimited else " Think"}, {"token": "\n\n"},
              answer, {"token": "<|im_end|>"}]
    model = ProbeModel({"content": "B", "reasoning_content": "Consider A", "logprobs": tokens}, count=2)
    result = LogitPSufficient(model).evaluate([], "candidate")
    assert result.score == (pytest.approx(expected) if expected is not None else None)


def test_logit_allows_terminal_token_without_reasoning():
    tokens = [LOGIT["logprobs"][0], {"token": "<|im_end|>"}]
    model = ProbeModel({"content": "B", "logprobs": tokens}, count=2)
    assert LogitPSufficient(model).evaluate([], "candidate").score == pytest.approx(.3)


def test_zero_for_a_outside_complete_distinct_top_k():
    top = [{"token": "B", "logprob": -.3}, {"token": "C", "logprob": -2}]
    for candidates in [top, top[:1], [top[0], top[0]]]:
        tokens = [{**top[0], "top_logprobs": candidates}]
        model = ProbeModel({"content": "B", "logprobs": tokens}, count=2)
        result = LogitPSufficient(model).evaluate([], "candidate")
        if candidates == top:
            assert result.score == 0.0
            assert result.metadata["score_source"] == "a_outside_top_k"
            assert "error" not in result.metadata
            assert result.metadata["upper_bound"] == pytest.approx(math.exp(-2))
        else:
            assert result.score is None
            assert result.metadata["error"] == "missing_logprob_a"
            assert "upper_bound" not in result.metadata


@pytest.mark.parametrize("raw", ["not json", "[]", "[{},{}]", "{}", "[null]",
                                 '[{"diagnosis":"x","probability":true}]',
                                 '[{"diagnosis":"x","probability":1.1}]',
                                 '[{"diagnosis":"x","probability":NaN}]',
                                 '[{"diagnosis":" ","probability":0}]'])
def test_invalid_top1_is_missing(raw):
    assert VerbalizedTop1(ProbeModel(raw)).evaluate([]).score is None


def test_online_is_reserved_and_makes_no_model_requests(run, monkeypatch):
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: pytest.fail("unexpected call"))
    out = evaluate_run(run, EvaluationConfig(confidence={"method": "online"}), dimension="confidence")
    assert json.loads((out / "metrics.json").read_text())["dimensions"]["confidence"] == {
        "status": "not_implemented"}
