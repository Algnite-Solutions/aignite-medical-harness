"""Closed-choice QA with case-sensitive options for each question."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import Any

from ..data import Dataset
from .base import BaseEvaluator, BaseScorer, Decisions
from .schemas import EpisodeEvaluation, EvaluationResult, ScorerReport, TurnEvaluation
from .turns import iter_turns, validate_labels

SCORER = "closed_qa_choice"


class ChoiceEvaluator(BaseEvaluator):
    """A wrong option is valid. A blank or out-of-vocabulary answer is invalid."""

    name = "accuracy"

    def evaluate(self, prediction: str, reference: str, **context: Any) -> EvaluationResult:
        """Score a prediction after the scorer validates the options and reference."""
        valid = prediction in context["options"]
        score = float(valid and prediction == reference)
        return EvaluationResult(score=score, valid_answer=valid, metrics={self.name: score})


class ClosedQAChoiceScorer(BaseScorer):
    """Count exact option matches over all expected turns."""

    name = SCORER
    primary_metric = "accuracy"

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Accept a plain option or a single-key answer.choice object."""
        evaluator = ChoiceEvaluator()
        per = {episode.id: EpisodeEvaluation() for episode in dataset.episodes}
        terminations = Counter()
        failures = 0
        for eid, row, target, answer in iter_turns(dataset, decisions):
            options = validate_labels(target.get("options"))
            gold = target.get("answer")
            if not isinstance(gold, dict) or gold.get("choice") not in options:
                raise ValueError(f"invalid choice reference: {eid}/{row['turn_id']}")
            choice = answer["choice"] if isinstance(answer, dict) and set(answer) == {"choice"} else answer
            if row["termination"] != "completed" or not isinstance(choice, str):
                choice = ""
            result = evaluator.evaluate(choice, gold["choice"], options=options)
            turn = TurnEvaluation.from_row(row, self.primary_metric, {evaluator.name: result})
            failed = row["termination"] not in {"completed", "invalid_decision"}
            turn.metrics["execution_failed"] = failed
            failures += failed
            terminations[row["termination"]] += 1
            per[eid].turns.append(turn)
        return self._report(per, {
            "execution_failure_count": failures,
            "termination_counts": dict(sorted(terminations.items())),
        })


score_closed_qa_choice = ClosedQAChoiceScorer()
