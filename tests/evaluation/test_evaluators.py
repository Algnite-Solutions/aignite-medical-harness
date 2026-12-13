"""Shared contract and boundary cases for single-answer evaluators."""

import pytest

from ama.evaluation import (
    BaseMetric,
    Classification,
    Evaluator,
    KeywordMatch,
    EvaluationResult,
    ExactMatchEvaluator,
    LLMJudge,
    TokenF1Evaluator,
)
from tests.support.fakes import FakeModel


@pytest.mark.parametrize(
    "evaluator, context",
    [
        pytest.param(KeywordMatch(), {}, id="keyword_match"),
        pytest.param(ExactMatchEvaluator(), {}, id="exact_match"),
        pytest.param(TokenF1Evaluator(), {}, id="token_f1"),
        pytest.param(Classification(), {"options": ["left lung", "right lung"]}, id="choice"),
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
    assert isinstance(evaluator, BaseMetric)
    result = evaluator.evaluate(prediction, "left lung", **context)

    assert isinstance(result, EvaluationResult)
    assert result.score == expected_score
    assert result.valid_answer is expected_valid
    assert Evaluator([evaluator]).evaluate(prediction, "left lung", **context)[evaluator.name] == result


def test_exact_match_rejects_two_empty_strings():
    result = ExactMatchEvaluator().evaluate("", "")
    assert result.score == 0.0
    assert result.valid_answer is False


def test_token_f1_counts_repeated_tokens():
    result = TokenF1Evaluator().evaluate("red red", "red")
    assert result.score == pytest.approx(2 / 3)
    assert result.valid_answer is True


def test_choice_distinguishes_wrong_from_invalid():
    evaluator = Classification()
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


@pytest.mark.parametrize("prediction, score", [
    ("acute appendicitis", 1), ("APPENDICEAL inflammation.", 1),
    ("no evidence of appendicitis", 0), ("appendicitis ruled out", 0),
    ("appendicitis or pancreatitis", 0), ("pseudoappendicitis", 0),
    ("pancreatitis", 0), ("", 0),
])
def test_keyword_synonyms_and_ambiguity(prediction, score):
    metric = KeywordMatch({"appendicitis": ["appendiceal inflammation"], "pancreatitis": []})
    assert metric.evaluate(prediction, "appendicitis").score == score


def test_metrics_are_independent_of_order():
    metrics = [Classification(("appendicitis", "pancreatitis")), KeywordMatch()]
    args = ("acute appendicitis", "appendicitis")
    results = Evaluator(metrics).evaluate(*args)
    assert results == Evaluator(reversed(metrics)).evaluate(*args)
    assert results["classification"].score == 0
    assert results["keyword_match"].score == 1


def test_duplicate_metric_fails_before_model_call():
    with pytest.raises(ValueError, match="duplicate metric name"):
        Evaluator([LLMJudge(lambda _: pytest.fail()), KeywordMatch(), KeywordMatch()])
