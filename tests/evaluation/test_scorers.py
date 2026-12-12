"""Shared report contract for dataset scorers."""

import json

import pytest

from ama.data import load_dataset
from ama.evaluation import BaseScorer, EpisodeEvaluation, RateMetric, ScorerReport, TurnEvaluation
from ama.scorer import REGISTRY
from tests.support.data import write_dataset


@pytest.mark.parametrize(
    "name, primary, target, wrong, rules",
    [
        ("open_qa", "exact_match", {"answer": "left lung"}, "heart", {}),
        ("closed_qa_choice", "accuracy", {"answer": {"choice": "A"}, "options": ["A", "B"]}, "B", {}),
        ("classification_top1", "accuracy", {"answer": {"label": "clear"}}, "opacity",
         {"labels": ["clear", "opacity"]}),
        ("mimic_cdm", "diagnosis_accuracy", {"answer": {"diagnosis": "appendicitis"}}, "pancreatitis", {}),
    ],
    ids=["open_qa", "closed_qa_choice", "classification_top1", "mimic_cdm"],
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
