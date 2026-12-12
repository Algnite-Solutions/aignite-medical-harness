"""Shared contract and boundary cases for single-answer evaluators."""

import pytest

from ama.evaluation import (
    BaseEvaluator,
    ChoiceEvaluator,
    EvaluationResult,
    ExactMatchEvaluator,
    LLMJudge,
    TokenF1Evaluator,
)
from tests.support.fakes import FakeModel


@pytest.mark.parametrize(
    "evaluator, context",
    [
        pytest.param(ExactMatchEvaluator(), {}, id="exact_match"),
        pytest.param(TokenF1Evaluator(), {}, id="token_f1"),
        pytest.param(ChoiceEvaluator(), {"options": ["left lung", "right lung"]}, id="choice"),
        pytest.param(LLMJudge(lambda _: '{"verdict": "correct"}'), {}, id="llm_judge"),
    ],
)
@pytest.mark.parametrize(
    "prediction, expected_score, expected_valid",
    [
        pytest.param("left lung", 1.0, True, id="correct"),
        pytest.param("", 0.0, False, id="empty"),
        pytest.param("   ", 0.0, False, id="whitespace"),
    ],
)
def test_evaluator_contract(evaluator, context, prediction, expected_score, expected_valid):
    assert isinstance(evaluator, BaseEvaluator)
    result = evaluator.evaluate(prediction, "left lung", **context)

    assert isinstance(result, EvaluationResult)
    assert result.score == expected_score
    assert result.valid_answer is expected_valid
    assert result.metrics[evaluator.name] == result.score


def test_exact_match_rejects_two_empty_strings():
    result = ExactMatchEvaluator().evaluate("", "")
    assert result.score == 0.0
    assert result.valid_answer is False


def test_token_f1_counts_repeated_tokens():
    result = TokenF1Evaluator().evaluate("red red", "red")
    assert result.score == pytest.approx(2 / 3)
    assert result.valid_answer is True


def test_choice_distinguishes_wrong_from_invalid():
    evaluator = ChoiceEvaluator()
    options = ["A", "B"]
    wrong = evaluator.evaluate("B", "A", options=options)
    invalid = evaluator.evaluate("C", "A", options=options)
    assert wrong.score == invalid.score == 0.0
    assert wrong.valid_answer is True
    assert invalid.valid_answer is False


def test_llm_judge_preserves_partial_verdict():
    judge = LLMJudge(FakeModel('{"verdict": "partial", "reason": "missing laterality"}'))
    result = judge.evaluate("lung", "left lung")
    assert result.score == 0.5
    assert result.valid_answer is True
    assert result.metadata["verdict"] == "partial"
    assert result.metadata["reason"] == "missing laterality"
