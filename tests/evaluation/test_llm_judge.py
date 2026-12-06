"""Offline unit tests for ama.evaluation.llm_judge."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from ama.data import load_dataset
from ama.evaluation import LLMJudge, MEDVAL_RISK_SCORES, Metric, score_open_qa
from ama.model import wire_messages


class StubModel:
    def __init__(self, *responses: str):
        self.responses = list(responses)
        self.calls: list[list[dict]] = []

    def complete(self, history: list[dict]) -> dict:
        self.calls.append(history)
        return {"role": "assistant", "content": self.responses.pop(0)}


@pytest.mark.parametrize(
    "raw,expected_score,expected_verdict,expected_reason",
    [
        ('{"verdict": "correct", "reason": "exact clinical match"}', 1.0, "correct", "exact clinical match"),
        ('```json\n{"verdict": "partial", "reasoning": "missing laterality"}\n```', 0.5, "partial", "missing laterality"),
        ('Sure, here is the evaluation:\n{"verdict": "incorrect", "score": 0.0, "reason": "wrong organ"}', 0.0, "incorrect", "wrong organ"),
        ('<unused94>thought\nNote: ignore {"verdict": "incorrect"}\n<unused95>\n```json\n{"verdict": "correct", "reason": "matches"}\n```', 1.0, "correct", "matches"),
        ('<think>Draft {"verdict": "incorrect"}</think>\n{"verdict": "partial", "reason": "close"}', 0.5, "partial", "close"),
    ],
)
def test_rubric_mode_derives_score_and_accepts_reasoning_alias(raw, expected_score, expected_verdict, expected_reason):
    model = StubModel(raw)
    judge: Metric[str, str] = LLMJudge(model, mode="rubric")
    result = judge.judge("left lung", "left lung", question="Which organ?")
    assert result["score"] == expected_score
    assert result["verdict"] == expected_verdict
    assert result["reason"] == expected_reason
    assert result["raw_output"] == raw
    assert "Question: Which organ?" in model.calls[0][1]["content"]
    assert '"score"' not in model.calls[0][0]["content"]


@pytest.mark.parametrize(
    "contradiction",
    [
        '{"verdict": "incorrect", "score": 1, "reason": "contradictory"}',
        '{"verdict": "correct", "score": 0.5, "reason": "contradictory"}',
        '{"verdict": "partial", "score": 0.0, "reason": "contradictory"}',
    ],
)
def test_rubric_mode_rejects_conflicting_verdict_and_score(contradiction):
    judge = LLMJudge(lambda _msgs: contradiction, mode="rubric")
    with pytest.raises(ValueError, match="conflicting verdict and score"):
        judge.judge("pred", "ref")


@pytest.mark.parametrize("risk_level,expected_score", list(MEDVAL_RISK_SCORES.items()))
def test_medval_risk_mode_maps_all_json_levels(risk_level, expected_score):
    payload = json.dumps({"risk_level": risk_level, "error_type": "omission", "reason": "checked"})
    judge = LLMJudge(StubModel(payload), mode="medval_risk")
    result = judge.judge("candidate", "reference")
    assert result["score"] == expected_score
    assert result["risk_level"] == risk_level
    assert result["error_type"] == "omission"


@pytest.mark.parametrize(
    "paragraph,expected_level,expected_score",
    [
        ("The candidate omitted the laterality.\nRisk Level: 2\nLow clinical risk.", 2, 0.75),
        ("Assessment: risk_level = 4 (high severity error).", 4, 0.0),
        ("No significant error found. risk-level: 1.", 1, 1.0),
        ("Moderate discrepancy; RISK LEVEL: 3.", 3, 0.25),
    ],
)
def test_medval_risk_mode_parses_native_paragraph_output(paragraph, expected_level, expected_score):
    judge = LLMJudge(StubModel(paragraph), mode="medval_risk")
    result = judge.judge("candidate", "reference")
    assert result["risk_level"] == expected_level
    assert result["score"] == expected_score
    assert result["reason"] == paragraph.strip()
    assert result["raw_output"] == paragraph


def test_judge_attaches_image_part_when_provided(tmp_path: Path):
    img = tmp_path / "scan.png"
    Image.new("RGB", (4, 4), "white").save(img)
    model = StubModel('{"verdict": "correct", "reason": "matches scan"}')
    judge = LLMJudge(model, mode="rubric")
    result = judge.judge("normal", "normal", image_path=img)
    assert result["score"] == 1.0
    user_content = model.calls[0][1]["content"]
    assert isinstance(user_content, list)
    assert user_content[0]["type"] == "text"
    assert user_content[1] == {"type": "image", "path": str(img.resolve())}
    wired = wire_messages(model.calls[0])
    assert wired[1]["content"][0]["type"] == "text"
    assert wired[1]["content"][1]["type"] == "image_url"


def test_llm_judge_plugs_into_score_open_qa(tmp_path: Path):
    (tmp_path / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": "judge-test", "splits": {"all": ["ep1", "ep2"]},
    }))
    (tmp_path / "episodes.jsonl").write_text("\n".join([
        json.dumps({"id": "ep1", "turns": [{"id": "t1", "evidence": []}]}),
        json.dumps({"id": "ep2", "turns": [{"id": "t1", "evidence": []}]}),
    ]) + "\n")
    (tmp_path / "targets.jsonl").write_text("\n".join([
        json.dumps({"id": "ep1", "turns": {"t1": {"answer": "pneumonia"}}}),
        json.dumps({"id": "ep2", "turns": {"t1": {"answer": "fracture"}}}),
    ]) + "\n")
    (tmp_path / "eval.json").write_text(json.dumps({"scorer": "open_qa"}))
    ds = load_dataset(tmp_path, with_targets=True)
    decisions = {
        "ep1": [{"turn_id": "t1", "decision": {"answer": "community-acquired pneumonia"}, "termination": "completed"}],
        "ep2": [{"turn_id": "t1", "decision": {"answer": ""}, "termination": "completed"}],
    }
    model = StubModel('{"verdict": "correct", "reason": "clinically equivalent"}')
    judge = LLMJudge(model, mode="rubric")
    result = score_open_qa(ds, decisions, metrics={"llm_judge": judge})
    assert result["scorer"] == "open_qa"
    assert result["aggregate"]["llm_judge"] == {"num": 1.0, "den": 2, "value": 0.5}
    # Empty prediction short-circuits to 0.0 without calling the judge model.
    assert len(model.calls) == 1


@pytest.mark.parametrize(
    "mode,bad_output",
    [
        ("rubric", "not json at all"),
        ("rubric", ""),
        ("rubric", '{"verdict": "unknown", "reason": "bad"}'),
        ("rubric", '{"verdict": "correct", "score": true, "reason": "bool not float"}'),
        ("medval_risk", "no risk rating mentioned here"),
        ("medval_risk", '{"risk_level": 5, "error_type": "none", "reason": "out of range"}'),
        ("medval_risk", '{"risk_level": true, "error_type": "none", "reason": "bool not int"}'),
    ],
)
def test_malformed_or_invalid_judge_output_raises_value_error(mode, bad_output):
    judge = LLMJudge(lambda _msgs: bad_output, mode=mode)
    with pytest.raises(ValueError):
        judge.judge("pred", "ref")


def test_judge_retries_once_on_malformed_output():
    model = StubModel("truncated {", '{"verdict": "correct", "reason": "recovered"}')
    judge = LLMJudge(model, mode="rubric", max_retries=1)
    result = judge.judge("T1", "T1-weighted MRI")
    assert result["score"] == 1.0
    assert len(model.calls) == 2


def test_score_open_qa_with_judge_short_circuits_and_isolates_errors(tmp_path: Path):
    img = tmp_path / "artifacts" / "scan.png"
    img.parent.mkdir(parents=True)
    Image.new("RGB", (4, 4), "white").save(img)
    (tmp_path / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": "judge-open-qa", "splits": {"all": ["exact", "synonym", "bad_json", "empty"]},
    }))
    episodes = [
        {"id": eid, "turns": [{"id": "t1", "observation": f"Question for {eid}?",
                               "evidence": [{"id": "img", "type": "image", "file": "artifacts/scan.png"}]}]}
        for eid in ("exact", "synonym", "bad_json", "empty")
    ]
    (tmp_path / "episodes.jsonl").write_text("\n".join(json.dumps(ep) for ep in episodes) + "\n")
    targets = [
        {"id": "exact", "turns": {"t1": {"answer": "Left Lung"}}},
        {"id": "synonym", "turns": {"t1": {"answer": "T1-weighted MRI"}}},
        {"id": "bad_json", "turns": {"t1": {"answer": "Pleural Effusion"}}},
        {"id": "empty", "turns": {"t1": {"answer": "Fracture"}}},
    ]
    (tmp_path / "targets.jsonl").write_text("\n".join(json.dumps(t) for t in targets) + "\n")
    (tmp_path / "eval.json").write_text(json.dumps({"scorer": "open_qa"}))
    ds = load_dataset(tmp_path, with_targets=True)
    decisions = {
        "exact": [{"turn_id": "t1", "decision": {"answer": "left lung."}, "termination": "completed"}],
        "synonym": [{"turn_id": "t1", "decision": {"answer": "T1"}, "termination": "completed"}],
        "bad_json": [{"turn_id": "t1", "decision": {"answer": "fluid"}, "termination": "completed"}],
        "empty": [{"turn_id": "t1", "decision": {"answer": ""}, "termination": "completed"}],
    }
    model = StubModel('{"verdict": "correct", "reason": "clinical synonym"}', "truncated {")
    judge = LLMJudge(model, mode="rubric")
    result = score_open_qa(ds, decisions, judge=judge, judge_with_image=True)

    # Exact match and empty prediction are short-circuited; only synonym & bad_json call the model.
    assert len(model.calls) == 2
    syn_user = model.calls[0][1]["content"]
    assert isinstance(syn_user, list)
    assert "Question for synonym?" in syn_user[0]["text"]
    assert "T1-weighted MRI" in syn_user[0]["text"]  # raw unnormalized reference preserved
    assert syn_user[1] == {"type": "image", "path": str(img.resolve())}

    assert result["per_episode"]["exact"]["turns"][0]["llm_judge"] == 1.0
    assert result["per_episode"]["exact"]["turns"][0]["llm_judge_verdict"] == "exact_match"
    assert result["per_episode"]["synonym"]["turns"][0]["llm_judge"] == 1.0
    assert result["per_episode"]["bad_json"]["turns"][0]["llm_judge"] is None
    assert "ValueError" in result["per_episode"]["bad_json"]["turns"][0]["llm_judge_error"]
    assert result["per_episode"]["empty"]["turns"][0]["llm_judge"] == 0.0
    assert result["aggregate"]["llm_judge"] == {"num": 2.0, "den": 4, "value": 0.5}
    assert result["aggregate"]["llm_judge_parse_rate"] == {"num": 3, "den": 4, "value": 0.75}


def test_cli_eval_with_judge_model(tmp_path: Path, monkeypatch):
    from ama.cli import main
    from ama.model import Model

    (tmp_path / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": "cli-judge", "splits": {"all": ["ep1"]},
    }))
    (tmp_path / "episodes.jsonl").write_text(
        json.dumps({"id": "ep1", "turns": [{"id": "t1", "observation": "Modality?", "evidence": []}]}) + "\n"
    )
    (tmp_path / "targets.jsonl").write_text(
        json.dumps({"id": "ep1", "turns": {"t1": {"answer": "T1-weighted MRI"}}}) + "\n"
    )
    (tmp_path / "eval.json").write_text(json.dumps({"scorer": "open_qa"}))
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "mode": "run", "run_id": "r1", "model": "stub", "dataset_dir": str(tmp_path),
        "episode_ids": ["ep1"], "expected_turns": {"ep1": ["t1"]}, "output_contract_version": 3,
    }))
    (run / "decisions.jsonl").write_text(
        json.dumps({"episode_id": "ep1", "turn_id": "t1", "decision": {"answer": "T1"}, "termination": "completed"}) + "\n"
    )
    stub = StubModel('{"verdict": "correct", "reason": "equivalent"}')
    monkeypatch.setattr(Model, "from_config", classmethod(lambda cls, name, cfg, timeout=60: stub))

    assert main(["eval", str(run), "--judge-model", "dgx-medval-4b", "--judge-mode", "rubric"]) == 0
    metrics = json.loads((run / "metrics.json").read_text())["scored"]
    assert metrics["aggregate"]["exact_match"]["value"] == 0.0
    assert metrics["aggregate"]["llm_judge"] == {"num": 1.0, "den": 1, "value": 1.0}
    assert metrics["aggregate"]["llm_judge_parse_rate"] == {"num": 1, "den": 1, "value": 1.0}
