"""The same task and grading protocol must produce identical inputs across models."""
import json

import pytest

from ama.evaluation import LLMJudge, score_verdict
from ama.evaluation.dispatch import evaluate_run
from ama.evaluation.schemas import EvaluationConfig
from ama.runner import execute
from tests.support.data import rows
from tests.support.fakes import FakeModel, decision

NATIVE = """[[ ## reasoning ## ]]
An added detail is undocumented.
[[ ## errors ## ]]
None
[[ ## risk_level ## ]]
1
[[ ## completed ## ]]"""


@pytest.mark.parametrize("reply", [NATIVE, "Reasoning: Checked\nErrors: None\nrisk_level: 1\ncompleted."])
def test_native_verdict_is_independent_of_score_mapping(reply):
    model = FakeModel(reply)
    judge = LLMJudge(model, mode="medval_native", task_instruction="Evaluate the supplied claim.")
    result = judge.judge(candidate="Candidate", reference="Reference")
    assert result["native_verdict"] == result["risk_level"] == 1
    assert result["errors"] == "None"
    assert score_verdict(result["native_verdict"], {"1": 0.9}) == 0.9
    assert result["score"] == 1 and len(model.requests) == 1
    with pytest.raises(ValueError, match="mapping"):
        score_verdict(1, {"1": 2})


@pytest.mark.parametrize("reply", [
    NATIVE.replace("\n1\n", "\n5\n"), NATIVE.replace("\n1\n", "\n1.5\n"),
    NATIVE + NATIVE, NATIVE.replace("None", ""), NATIVE.replace("\n1\n", "\n1 or 2\n"),
    "Risk Level: 1", "Reasoning: result\nErrors: None\nrisk_level: 1\nrisk_level: 4",
])
def test_native_rejects_missing_or_conflicting_fields(reply):
    judge = LLMJudge(FakeModel(reply), mode="medval_native", max_retries=0)
    with pytest.raises(ValueError, match="native MedVAL"):
        judge.judge("prediction", "reference", question="Q")


def test_identical_cross_model_protocol_and_separate_diagnosis_metric(tmp_path):
    submitted = json.loads(decision("t1", "Acute appendicitis with perforation"))
    submitted["reasoning_summary"] = "Illustrative reasoning."
    run = execute("datasets/mimic_cdm_demo/open_qa", FakeModel(json.dumps(submitted)),
                  episode_ids=["1"], runs_root=tmp_path)
    inputs, snapshots = [], []
    for alias in ("dgx-medval-4b", "dgx-qwen36"):
        judge = FakeModel(NATIVE)
        judge.config = {"model": alias, "temperature": 0, "top_p": 0.8, "api_key_env": "PRIVATE"}
        cfg = EvaluationConfig(answer={"task": "diagnosis", "judge_prompt": "medval_native",
                                       "judge_model": alias})
        output = evaluate_run(run, cfg, dimension="answer", judge_models={"answer": judge})
        snapshot = json.loads((output / "config.json").read_text())["judges"]["answer"]
        assert snapshot.pop("model") == alias and snapshot["top_p"] == 0.8
        assert snapshot["scoring_policy"]["2"] == 0.75 and "PRIVATE" not in str(snapshot)
        assert "undocumented" in snapshot["task_instruction"] and "contradiction" in snapshot["task_instruction"]
        snapshots.append(snapshot)
        messages, tools = judge.requests[0]
        assert tools is None and len(messages) == 1
        prompt = messages[0]["content"]
        assert "Illustrative reasoning." in prompt and "anemia" not in prompt
        assert "Acute appendicitis with perforation" in prompt.split("[[ ## output ## ]]")[0]
        inputs.append(messages)
        row, = rows(output, "results.jsonl")
        assert row["metadata"]["native_verdict"] == 1 and row["metrics"]["coarse_label_match"]
        metrics = json.loads((output / "metrics.json").read_text())["dimensions"]["answer"]["aggregate"]["open_qa"]
        assert metrics["coarse_label_accuracy"]["value"] == 1
    assert inputs[0] == inputs[1] and snapshots[0] == snapshots[1]


def test_reserved_dimensions_have_independent_factories_and_do_not_open_targets(tmp_path, monkeypatch):
    from ama.evaluation import GroundingEvaluation, ConfidenceEvaluation
    from tests.support.data import dataset

    folder = dataset(tmp_path)
    run = execute(folder, FakeModel(decision(), decision("t2")), runs_root=tmp_path / "runs")
    folder.rename(tmp_path / "unmounted")
    cfg = EvaluationConfig(
        grounding={"enabled": True, "task": "reasoning_grounding", "judge_prompt": "medval_native",
                   "judge_model": "example"},
        confidence={"enabled": True, "method": "online"})
    observed = []

    def inspect(self, trajectory):
        observed.append(self.config)
        raise NotImplementedError

    for cls in (GroundingEvaluation, ConfidenceEvaluation):
        monkeypatch.setattr(cls, "evaluate", inspect)
    report = evaluate_run(run, cfg)
    assert observed == [cfg.grounding, cfg.confidence]
    assert observed[0].judge_model == "example" and observed[1].method == "online"
    assert not rows(report, "results.jsonl")


@pytest.mark.parametrize("mode,expected_hash", [
    ("rubric", "d835b9fba23c79f3a8613e935b45ac003dc911c16531c5910fe2e1e0c8db3cb7"),
    ("medval_risk", "0300aa9fa9f07332ea32812ccfe00c69961ea33a0d76d5306f7c2f3de4950728"),
])
def test_reference_comparison_preserves_the_original_qa_protocol(mode, expected_hash):
    config = EvaluationConfig(answer={"judge_model": "example", "judge_prompt": mode})
    judge = LLMJudge.from_config(config.answer, None, 60, model=FakeModel())
    assert judge.snapshot()["prompt_sha256"] == expected_hash
    before = judge.messages("saved answer", "label", question="Q")
    after = judge.messages("saved answer", "primary", question="Q")
    assert before[0] == after[0]
    assert json.loads(after[1]["content"]) == {
        **json.loads(before[1]["content"]), "reference_answer": "primary"}
