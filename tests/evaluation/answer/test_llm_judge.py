"""Offline parser and retry cases adapted from PR #49."""
import json

import pytest

from ama.evaluation.answer.llm_judge import LLMJudge, MEDVAL_RISK_SCORES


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
    judge = LLMJudge(model, mode="rubric")
    result = judge.judge("left lung", "left lung", question="Which organ?")
    assert result["score"] == expected_score
    assert result["verdict"] == expected_verdict
    assert result["reason"] == expected_reason
    assert "raw_output" not in result
    assert json.loads(model.calls[0][1]["content"])["question"] == "Which organ?"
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
    assert "raw_output" not in result


@pytest.mark.parametrize(
    "mode,bad_output",
    [
        ("rubric", "not json at all"),
        ("rubric", '<think>draft {"verdict":"correct"}'),
        ("medval_risk", 'Risk Level: 1 {"risk_level":'),
        ("rubric", ""),
        ("rubric", '{"verdict": "unknown", "reason": "bad"}'),
        ("rubric", '{"verdict": "correct", "score": true, "reason": "bool not float"}'),
        ("medval_risk", "no risk rating mentioned here"),
        ("medval_risk", "Risk Level: 2.5"),
        ("medval_risk", "Risk Level: 1 or Risk Level: 4"),
        ("rubric", '{"risk_level": 1}'),
        ("medval_risk", '{"verdict": "correct"}'),
        ("medval_risk", '{"risk_level": 3, "score": 0.75}'),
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
