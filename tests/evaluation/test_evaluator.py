"""Shared report contract for dataset scorers."""

import json

import pytest

from ama.data import load_dataset
from ama.evaluation import (
    Evaluator, EpisodeEvaluation, KeywordMatch, LLMJudge,
    RateMetric, EvaluationReport, TurnEvaluation,
)
from ama.scorer import REGISTRY
from tests.support.data import write_dataset
from tests.support.fakes import FakeModel


@pytest.mark.parametrize(
    "name, metric_name, target, wrong, rules",
    [
        ("open_qa", "keyword_match", {"answer": "left lung"}, "heart", {}),
        ("closed_qa_choice", "classification", {"answer": {"choice": "A"}, "options": ["A", "B"]}, "B", {}),
        ("classification_top1", "classification", {"answer": {"label": "clear"}}, "opacity",
         {"labels": ["clear", "opacity"]}),
        ("mimic_cdm", "keyword_match", {"answer": {"diagnosis": "appendicitis"}}, "pancreatitis", {}),
    ],
    ids=["open_qa", "closed_qa_choice", "classification_top1", "mimic_cdm"],
)
def test_scorer_contract(tmp_path, name, metric_name, target, wrong, rules):
    """Distinguish correctness, answer validity and submission on the same four turns."""
    ids = ["correct", "wrong", "blank", "missing"]
    episodes = [{"id": eid, "turns": [{"id": "t1", "evidence": []}]} for eid in ids]
    targets = [{"id": eid, "turns": {"t1": target}} for eid in ids]
    write_dataset(tmp_path, episodes, targets)
    (tmp_path / "eval.json").write_text(json.dumps({"scorer": name, "rules": rules}))
    dataset = load_dataset(tmp_path, with_targets=True)
    decisions = {
        eid: [{
            "turn_id": "t1",
            "decision": {"answer": answer},
            "termination": "completed",
            "output_validation": {"strict_compliance": False},
        }]
        for eid, answer in (("correct", target["answer"]), ("wrong", wrong), ("blank", ""))
    }

    scorer = REGISTRY[name]
    assert isinstance(scorer, Evaluator)
    report = scorer.evaluate_dataset(dataset, decisions)

    assert isinstance(report, EvaluationReport)
    assert report.scorer == scorer.name == name
    assert "primary_metric" not in report.model_dump()
    assert set(report.per_episode) == set(ids)
    for metric, count in ((metric_name, 1), ("valid_answer_rate", 2), ("completion", 3)):
        rate = report.aggregate[metric]
        assert isinstance(rate, RateMetric)
        assert (rate.num, rate.den, rate.value) == (count, 4, count / 4)

    for eid, episode in report.per_episode.items():
        assert isinstance(episode, EpisodeEvaluation)
        assert len(episode.turns) == 1
        turn = episode.turns[0]
        assert isinstance(turn, TurnEvaluation)
        assert turn.turn_id == "t1"
        assert turn.submitted == (eid != "missing")
        assert turn.valid_answer == (eid in {"correct", "wrong"})
        assert turn.metrics[metric_name] == (1.0 if eid == "correct" else 0.0)

    correct = report.per_episode["correct"].turns[0]
    assert correct.termination == "completed"
    assert correct.strict_output_compliance is False
    assert report.per_episode["missing"].turns[0].termination == "not_executed"


@pytest.mark.parametrize("name", [
    "completion", "valid_answer_rate", "output_quality", "answer_object_format",
    "binary_valid_choice_rate", "llm_judge", "llm_judge_parse_rate",
])
def test_rejects_metric_collisions_before_judging(name):
    metric = KeywordMatch()
    metric.name = name
    model = FakeModel('{"verdict": "incorrect"}')
    with pytest.raises(ValueError, match=name):
        Evaluator([metric, LLMJudge(model)])
    assert not model.requests


@pytest.mark.parametrize("binary, opened, yes, phrase", [
    ({"question_type": "closed_yes_no", "answer": {"text": "yes"}},
     {"question_type": "open", "answer": {"text": "left lung"}},
     {"text": "YES!"}, {"text": "left pulmonary field"}),
    ({"answer_type": "CLOSED", "answer": "yes"},
     {"answer_type": "CLOSED", "answer": "left lung"}, "YES!", "left pulmonary field"),
], ids=["vqa_rad", "slake"])
def test_mixed_qa_judges_only_nonbinary_answers(tmp_path, binary, opened, yes, phrase):
    turns = [{"id": tid, "evidence": []} for tid in ("a", "b")]
    write_dataset(tmp_path, [{"id": "ep", "turns": turns}],
                  [{"id": "ep", "turns": {"a": binary, "b": opened}}])
    ds = load_dataset(tmp_path, with_targets=True)
    decisions = {"ep": [{"turn_id": tid, "decision": {"answer": value}, "termination": "completed"}
                        for tid, value in (("a", yes), ("b", phrase))]}
    model = FakeModel('{"verdict": "correct"}')
    report = REGISTRY["open_qa"](ds, decisions, judge=LLMJudge(model))
    first, second = report["per_episode"]["ep"]["turns"]
    assert first["metrics"] == {"classification": 1}
    assert second["metrics"] == {"keyword_match": 0, "llm_judge": 1}
    assert len(model.requests) == 1
    for name in ("classification", "keyword_match", "llm_judge"):
        assert report["aggregate"][name]["den"] == 1
