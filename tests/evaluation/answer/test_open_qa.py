import json

import pytest

from ama.data import Decision
from ama.evaluation import AnswerEvaluation, LLMJudge
from ama.evaluation.answer import AnswerTarget, OpenQAEvaluator
from ama.trajectory import Trajectory
from tests.support.fakes import FakeModel


@pytest.mark.parametrize("candidate", [None, "  ", {"diagnosis": "appendicitis"}, ["appendicitis"]])
def test_invalid_open_answer_scores_zero_without_a_judge_call(candidate):
    model = FakeModel()
    result = OpenQAEvaluator(LLMJudge(model)).evaluate(
        candidate, "appendicitis", episode_id="e", observation_id="q")
    assert result.score == 0 and not result.metrics["valid_answer"]
    assert not model.requests


def test_public_interface_accepts_a_trajectory_without_recorder_metadata():
    trace = Trajectory(
        run_id="r", episode_id="e", messages=[{"role": "user", "content": "private history"}],
        decisions=[Decision(turn_id="a", answer="diagnosis", citations=[])], turns=[], events=[],
    )
    judge = FakeModel('{"verdict":"correct","reason":"equivalent"}')
    evaluation = AnswerEvaluation({"e": {
        "a": AnswerTarget(evaluator="open_qa", answer="reference"),
        "b": AnswerTarget(evaluator="classification", answer="Y", labels=["Y", "N"]),
    }}, judge=LLMJudge(judge))
    before = trace.model_dump()
    a, b = evaluation.evaluate(trace)
    assert trace.model_dump() == before
    assert a.score == 1 and a.turn_index is None and a.metadata["reason"] == "equivalent"
    assert b.score == 0 and b.metadata["termination"] == "not_executed"
    assert "private history" not in json.dumps(judge.requests)


@pytest.mark.parametrize("answer,matches", [
    ("Acute appendicitis with perforation", True), ("APPENDICITIS", True), ("Pancreatitis", False),
    ("No evidence of appendicitis", False), ("Appendicitis or pancreatitis", False), ("", False),
])
def test_coarse_label_is_independent_of_the_primary_grade(answer, matches):
    target = AnswerTarget(evaluator="open_qa", answer="Acute appendicitis with perforation",
                          coarse={"answer": "appendicitis", "labels": ["appendicitis", "pancreatitis"]},
                          review_flags=["unclear_line_boundary"])
    judge = FakeModel('{"verdict":"partial"}')
    evaluation = AnswerEvaluation({"e": {"t1": target}}, judge=LLMJudge(judge))
    trace = Trajectory(run_id="r", episode_id="e", messages=[], turns=[], events=[],
                       decisions=[Decision(turn_id="t1", answer=answer, citations=[])])
    row, = evaluation.evaluate(trace)
    assert row.metrics["coarse_label_match"] is matches
    assert row.metadata["reference_review_flags"] == ["unclear_line_boundary"]
    assert evaluation.summarize([row])["references_for_review"] == 1
    assert row.score == (0.5 if answer else 0)
