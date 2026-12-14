import pytest

from ama.evaluation.answer import BaseEvaluator, ClassificationEvaluator
from ama.evaluation.answer.evaluation import AnswerTarget


@pytest.mark.parametrize("prediction,score,valid", [
    ("YES", 1, True), (" Yes ", 1, True), ("no", 0, True),
    ("yes or no", 0, False), ("yes.", 0, False), ("", 0, False),
    ({"label": "yes"}, 0, False), (None, 0, False),
])
def test_fixed_vocabulary(prediction, score, valid):
    evaluator = ClassificationEvaluator()
    assert isinstance(evaluator, BaseEvaluator)
    result = evaluator.evaluate(prediction, "Yes", episode_id="e", observation_id="o", labels=["yes", "no"])
    assert result.score == score and result.metrics["valid_answer"] is valid
    assert result.dimension == "answer" and result.evaluator == "classification"


@pytest.mark.parametrize("labels", [None, [], ["yes"], ["a", "b"], ["yes", " YES "], ["yes", " "]])
def test_invalid_vocabulary_or_reference(labels):
    with pytest.raises(ValueError):
        AnswerTarget(evaluator="classification", answer="yes", labels=labels)
