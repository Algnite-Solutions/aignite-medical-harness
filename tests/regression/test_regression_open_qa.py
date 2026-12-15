"""The operator judges only selected CDM answers. The offline scorer has no model access."""
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from ama.evaluation import LLMJudge
from ama.evaluation.schemas import AnswerConfig
from ama.importers.mimic_cdm import import_mimic_cdm
from ama.regression import open_qa
from ama.regression.config import RegressionError
from ama.regression.execution import scoring_report
from ama.regression.inputs import read_json
from ama.regression.reporting import scorer_identity
from ama.runner import execute
from tests.support.fakes import FakeModel, decision
from tests.support.mimic_cdm import _source


@pytest.fixture
def sample(tmp_path, monkeypatch):
    root = tmp_path / "mimic_cdm"
    import_mimic_cdm(_source(tmp_path / "source"), root)
    dataset = root / "open_qa"
    first = json.loads(decision("t1", "Acute appendicitis"))
    first["reasoning_summary"] = "Clarifying text."
    agent = FakeModel(json.dumps(first), decision("t1", "Cholecystitis"))
    run = execute(dataset, agent, runs_root=tmp_path / "runs")
    manifest = read_json(run / "manifest.json")
    lock = SimpleNamespace(episode_ids=manifest["episode_ids"], expected_turns=manifest["expected_turns"])
    resources = {name: dataset / name for name in ("targets.jsonl", "eval.json")}
    config = open_qa.judge_config(read_json("ama.json")["models"])
    replies = dataset / "judge-replies.json"
    judge = FakeModel('{"verdict":"correct"}', '{"verdict":"partial"}')
    monkeypatch.setattr(open_qa, "Model", lambda *args, **kwargs: judge)
    return run, lock, dataset, resources, config, replies, judge


@pytest.mark.parametrize("change", ["missing", "reordered", "extra", "different_prompt"])
def test_replay_requires_the_exact_request_sequence(sample, change):
    *args, judge = sample
    run, _, dataset, _, _, path = args
    assert open_qa.record_replies(*args, timeout=60, deadline=time.monotonic() + 30) == 2
    data = read_json(path)
    if change == "missing":
        data["replies"].pop()
    elif change == "reordered":
        data["replies"].reverse()
    elif change == "extra":
        data["replies"].append(data["replies"][0])
    else:
        data["replies"][0][0] = "0" * 64
    path.chmod(0o600)
    path.write_text(json.dumps(data))
    with pytest.raises(RegressionError, match="scoring_failed"):
        open_qa.score_offline(run, dataset)
    assert len(judge.requests) == 2


@pytest.mark.parametrize("change", ["cohort", "budget", "invalid_verdict"])
def test_recording_failure_writes_no_replies(sample, change):
    *args, judge = sample
    _, lock, _, _, _, path = args
    deadline = time.monotonic() + 30
    if change == "cohort":
        lock.episode_ids.reverse()
    elif change == "budget":
        deadline = time.monotonic() - 1
    else:
        judge.replies = iter(["bad", "bad"])
    with pytest.raises(RegressionError):
        open_qa.record_replies(*args, timeout=60, deadline=deadline)
    assert len(judge.requests) == (2 if change == "invalid_verdict" else 0)
    assert not path.exists()


def test_assessment_requires_full_coverage_and_an_unambiguous_report(sample):
    *args, judge = sample
    run, _, dataset, *_ = args
    open_qa.record_replies(*args, timeout=60, deadline=time.monotonic() + 30)
    payload = json.loads(judge.requests[0][0][1]["content"])
    assert json.loads(payload["candidate_answer"]) == {
        "diagnosis": "Acute appendicitis", "reasoning_summary": "Clarifying text."}
    output = open_qa.score_offline(run, dataset)
    snapshot = read_json(output / "config.json")["judges"]["answer"]
    assert snapshot == LLMJudge.from_config(open_qa.load_rules(dataset / "eval.json").answer,
                                            "ama.json", 60).snapshot()
    assert output.stat().st_mode & 0o077 == 0o055
    assert (output / "metrics.json").stat().st_mode & 0o077 == 0o044
    for name in ("results.jsonl", "config.json"):
        assert (output / name).stat().st_mode & 0o077 == 0
    report, _ = scoring_report(run, "mimic-cdm", 2)
    assert report["scored"]["aggregate"]["open_qa_score"]["value"] == .75
    with pytest.raises(RegressionError, match="scoring_failed"):
        scoring_report(run, "mimic-cdm", 3)
    open_qa.score_offline(run, dataset)
    with pytest.raises(RegressionError, match="scoring_failed"):
        scoring_report(run, "mimic-cdm", 2)


def test_qwen_judge_matches_regression_without_changing_agent():
    models = read_json("ama.json")["models"]
    judge = LLMJudge.from_config(AnswerConfig(judge_model="dgx-qwen36-judge"), "ama.json", 60)
    assert judge.model.config == open_qa.judge_config(models) == models["dgx-qwen36-judge"]
    assert judge.snapshot().items() >= {
        "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
        "presence_penalty": 1.5, "repetition_penalty": 1.0, "enable_thinking": False,
    }.items()
    assert models["dgx-qwen36"]["temperature"] == 1
    assert models["dgx-qwen36"]["chat_template_kwargs"]["enable_thinking"] is True


def test_judge_requires_the_configured_dgx_service():
    with pytest.raises(RegressionError, match="judge_configuration_invalid"):
        open_qa.judge_config({"dgx-qwen36-judge": {"base_url": "https://example.invalid/v1", "model": "qwen3.6"}})


def test_regression_rejects_alternate_judge_before_recording(sample):
    *args, judge = sample
    rules = args[3]["eval.json"]
    rules.write_text('{"answer":{"enabled":true,"judge_model":"dgx-medval-4b"}}')
    with pytest.raises(RegressionError, match="scorer_mismatch"):
        open_qa.record_replies(*args, timeout=60, deadline=time.monotonic() + 30)
    assert not judge.requests


def test_grading_prompt_change_invalidates_identity_and_replay(sample, tmp_path, monkeypatch):
    from ama.evaluation import llm_judge

    *args, judge = sample
    run, _, dataset, *_ = args
    open_qa.record_replies(*args, timeout=60, deadline=time.monotonic() + 30)
    source = tmp_path / "src"
    shutil.copytree(Path("src/ama"), source / "ama")
    before = scorer_identity(source)
    directory = source / "ama/evaluation"
    path = directory / "grading_prompts.yaml"
    path.write_text(path.read_text().replace("diagnosis: |-", "diagnosis: |-\n  Updated rubric."))
    assert scorer_identity(source) != before
    monkeypatch.setattr(llm_judge, "files", lambda _: directory)
    with pytest.raises(RegressionError, match="scoring_failed"):
        open_qa.score_offline(run, dataset)
    assert len(judge.requests) == 2
