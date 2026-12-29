"""One grading prompt per dimension, independent of the chosen judge."""
import hashlib
import json

import pytest
import yaml

from ama.evaluation import LLMJudge, score_verdict
from ama.evaluation import llm_judge
from ama.evaluation.dispatch import evaluate_run
from ama.evaluation.schemas import EvaluationConfig
from ama.runner import execute
from tests.support.data import rows
from tests.support.fakes import FakeModel, decision


def test_packaged_prompts_are_selected_by_dimension():
    config = EvaluationConfig()
    source = llm_judge.files("ama.evaluation").joinpath("grading_prompts.yaml")
    prompts = yaml.safe_load(source.read_text(encoding="utf-8"))
    assert set(prompts) == {"diagnosis", "grounding_extractor", "grounding_verifier", "confidence"}
    for name, key in (("answer", "diagnosis"), ("grounding", "grounding_verifier"), ("confidence", "confidence")):
        dimension = getattr(config, name)
        assert dimension.prompt_key == key
        assert llm_judge.grading_prompt(key) == prompts[key]
    assert LLMJudge(None).system_prompt == prompts["diagnosis"]


@pytest.mark.parametrize("text", [
    "diagnosis: missing other dimensions",
    "diagnosis: '  '\ngrounding: example\nconfidence: example",
    "diagnosis: [malformed",
    "!!python/name:os.system",
])
def test_bad_prompt_file_fails_before_inference(tmp_path, monkeypatch, text):
    (tmp_path / "grading_prompts.yaml").write_text(text)
    monkeypatch.setattr(llm_judge, "files", lambda _: tmp_path)
    model = FakeModel()
    with pytest.raises(ValueError, match="grading_prompts.yaml"):
        LLMJudge(model)
    assert not model.requests


@pytest.mark.parametrize("extra", [{"judge_prompt": "risk"}, {"task": "qa"}, {"prompt_key": "grounding"}])
def test_configuration_cannot_switch_protocol_or_prompt_key(extra):
    with pytest.raises(ValueError):
        EvaluationConfig(answer=extra)


def test_identical_cross_model_rubric_and_separate_metrics(tmp_path):
    submitted = json.loads(decision("t1", "Acute appendicitis with perforation"))
    submitted["reasoning_summary"] = "Illustrative reasoning."
    run = execute("datasets/mimic_cdm_demo/open_qa", FakeModel(json.dumps(submitted)),
                  episode_ids=["1"], runs_root=tmp_path)
    inputs, snapshots = [], []
    for alias in ("dgx-medval-4b", "dgx-qwen36-judge"):
        judge = FakeModel('{"verdict":"correct","reason":"equivalent"}')
        judge.config = {"model": alias, "temperature": 0, "top_p": 0.8, "api_key_env": "PRIVATE"}
        cfg = EvaluationConfig(answer={"judge_model": alias})
        output = evaluate_run(run, cfg, dimension="answer", judge_models={"answer": judge})
        snapshot = json.loads((output / "config.json").read_text())["judges"]["answer"]
        assert snapshot.pop("model") == alias and snapshot["top_p"] == 0.8
        assert snapshot["scoring_policy"] == {"correct": 1, "partial": .5, "incorrect": 0}
        assert snapshot["prompt"] == "rubric" and snapshot["prompt_key"] == "diagnosis"
        assert "PRIVATE" not in str(snapshot)
        snapshots.append(snapshot)
        (messages, tools), = judge.requests
        assert tools is None and len(messages) == 2
        prompt = llm_judge.grading_prompt("diagnosis")
        assert messages[0] == {"role": "system", "content": prompt}
        assert snapshot["grading_prompt"] == prompt
        assert snapshot["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest()
        payload = json.loads(messages[1]["content"])
        assert payload["reference_answer"] == "Acute appendicitis with perforation"
        assert json.loads(payload["candidate_answer"]) == {
            "diagnosis": submitted["answer"], "reasoning_summary": submitted["reasoning_summary"]}
        assert "anemia" not in messages[1]["content"]
        inputs.append(messages)
        row, = rows(output, "results.jsonl")
        assert row["metadata"]["native_verdict"] == "correct" and row["metrics"]["coarse_label_match"]
        assert score_verdict(row["metadata"]["verdict"], snapshot["scoring_policy"]) == 1
        assert row["metadata"]["request_sha256"] == hashlib.sha256(
            json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    assert inputs[0] == inputs[1] and snapshots[0] == snapshots[1]


def test_reserved_dimensions_have_independent_factories_and_do_not_open_targets(tmp_path, monkeypatch):
    from ama.evaluation import GroundingEvaluation, ConfidenceEvaluation
    from tests.support.data import dataset

    folder = dataset(tmp_path)
    run = execute(folder, FakeModel(decision(), decision("t2")), runs_root=tmp_path / "runs")
    folder.rename(tmp_path / "unmounted")
    cfg = EvaluationConfig(
        grounding={"enabled": True, "judge_model": "example"},
        confidence={"enabled": True, "method": "online"})
    observed = []

    def inspect(self, trajectory):
        observed.append(self.config)
        raise NotImplementedError

    for cls in (GroundingEvaluation, ConfidenceEvaluation):
        monkeypatch.setattr(cls, "evaluate", inspect)
    report = evaluate_run(run, cfg, judge_models={"grounding": lambda messages, *, response_format: pytest.fail("unexpected call")})
    assert observed == [cfg.grounding, cfg.confidence]
    assert observed[0].judge_model == "example" and observed[1].method == "online"
    assert not rows(report, "results.jsonl")
