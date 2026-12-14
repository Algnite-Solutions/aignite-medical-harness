"""Offline parser and retry cases adapted from PR #49."""
import json

import pytest

from ama.evaluation import LLMJudge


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
def test_rubric_derives_score_and_accepts_reasoning_alias(raw, expected_score, expected_verdict, expected_reason):
    model = StubModel(raw)
    judge = LLMJudge(model)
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
def test_rubric_rejects_conflicting_verdict_and_score(contradiction):
    judge = LLMJudge(lambda _msgs: contradiction)
    with pytest.raises(ValueError, match="conflicting verdict and score"):
        judge.judge("pred", "ref")


@pytest.mark.parametrize("bad_output", [
    "not json at all", '<think>draft {"verdict":"correct"}', "", '{"verdict":"unknown"}',
    '{"verdict":"correct","score":true}', '{"verdict":[]}', '{"verdict":"correct","reason":false}',
    '{"risk_level":1}', '{"verdict":"correct"} {"verdict":"partial"}',
])
def test_invalid_judge_output_raises_value_error(bad_output):
    judge = LLMJudge(lambda _msgs: bad_output)
    with pytest.raises(ValueError):
        judge.judge("pred", "ref")


def test_single_attempt_can_disable_retries():
    model = StubModel("invalid")
    with pytest.raises(ValueError):
        LLMJudge(model, max_retries=0).judge("pred", "ref")
    assert len(model.calls) == 1


def test_judge_retries_once_on_malformed_output():
    model = StubModel("truncated {", '{"verdict": "correct", "reason": "recovered"}')
    judge = LLMJudge(model, max_retries=1)
    result = judge.judge("T1", "T1-weighted MRI")
    assert result["score"] == 1.0
    assert len(model.calls) == 2
