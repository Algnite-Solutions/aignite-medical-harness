"""Shared report contract for dataset scorers."""

import json

import pytest

from ama.data import load_dataset
from ama.evaluation import (
    BaseScorer, EpisodeEvaluation, ExactMatchEvaluator, LLMJudge, OpenQAScorer,
    RateMetric, ScorerReport, TurnEvaluation,
)
from ama.scorer import REGISTRY
from tests.support.data import write_dataset
from tests.support.fakes import FakeModel


@pytest.mark.parametrize("name", REGISTRY)
def test_registry_uses_named_scorers(name):
    scorer = REGISTRY[name]
    assert isinstance(scorer, BaseScorer)
    assert scorer.name == name
    assert scorer.primary_metric


@pytest.mark.parametrize(
    "name, primary, target, wrong, rules",
    [
        ("open_qa", "exact_match", {"answer": "left lung"}, "heart", {}),
        ("closed_qa_choice", "accuracy", {"answer": {"choice": "A"}, "options": ["A", "B"]}, "B", {}),
        ("classification_top1", "accuracy", {"answer": {"label": "clear"}}, "opacity",
         {"labels": ["clear", "opacity"]}),
        ("mimic_cdm", "diagnosis_accuracy", {"answer": {"diagnosis": "appendicitis"}}, "pancreatitis", {}),
        ("symptom2disease_v1", "disease_accuracy", {"answer": {"disease": "Acne"}}, "Migraine", {}),
        ("vqa_rad_automedbench_v1", "accuracy_heuristic",
         {"answer": {"text": "left lung"}, "question_type": "open"}, {"text": "heart"}, {}),
    ],
)
def test_scorer_contract(tmp_path, name, primary, target, wrong, rules):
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
    assert isinstance(scorer, BaseScorer)
    report = scorer.score(dataset, decisions)

    assert isinstance(report, ScorerReport)
    assert report.scorer == scorer.name == name
    assert report.primary_metric == scorer.primary_metric == primary
    assert set(report.per_episode) == set(ids)
    for metric, count in ((primary, 1), ("valid_answer_rate", 2), ("completion", 3)):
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
        assert turn.primary_score == (1.0 if eid == "correct" else 0.0)
        assert turn.primary_score == turn.metrics[primary] == turn.evaluators[primary].score

    correct = report.per_episode["correct"].turns[0]
    assert correct.termination == "completed"
    assert correct.strict_output_compliance is False
    assert report.per_episode["missing"].turns[0].termination == "not_executed"


@pytest.mark.parametrize("name, primary", [
    ("completion", "completion"),
    ("valid_answer_rate", "valid_answer_rate"),
    ("completion", "exact_match"),
    ("output_quality", "exact_match"),
    ("binary_accuracy", "exact_match"),
    ("binary_valid_choice_rate", "exact_match"),
    ("open_exact_match", "exact_match"),
    ("llm_judge", "exact_match"),
    ("llm_judge_parse_rate", "exact_match"),
])
def test_open_qa_rejects_metric_collisions_before_judging(tmp_path, name, primary):
    write_dataset(tmp_path, [{"id": "ep", "turns": [{"id": "t1", "evidence": []}]}],
                  [{"id": "ep", "turns": {"t1": {"answer": "left lung"}}}])
    config = {"scorer": "open_qa", "rules": {"binary_choices": ["yes", "no"]}}
    (tmp_path / "eval.json").write_text(json.dumps(config))
    dataset = load_dataset(tmp_path, with_targets=True)
    decisions = {"ep": [{"turn_id": "t1", "decision": {"answer": "heart"}, "termination": "completed"}]}
    evaluators = {"exact_match": ExactMatchEvaluator(), name: ExactMatchEvaluator()}
    model = FakeModel('{"verdict": "incorrect"}')

    with pytest.raises(ValueError, match=name):
        OpenQAScorer().score(dataset, decisions, evaluators=evaluators, primary_metric=primary,
                             judge=LLMJudge(model))
    assert not model.requests
