"""Apply a set of independent metrics to the same prediction."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..data import Dataset
from .base import BaseMetric, Decisions
from .metrics.llm_judge import LLMJudge
from .schemas import EpisodeEvaluation, EvaluationReport, EvaluationResult, RateMetric, TurnEvaluation
from .turns import iter_turns


class Evaluator:
    """Each metric contributes one named result, irrespective of ordering."""

    def __init__(self, metrics: Iterable[BaseMetric], *, name: str = "custom", answer_field: str | None = None):
        self.name = name
        self.answer_field = answer_field
        self.metrics = tuple(metrics)
        names = {"completion", "valid_answer_rate", "output_quality", "answer_object_format", "llm_judge_parse_rate"}
        if not self.metrics:
            raise ValueError("expected at least one metric")
        for metric in self.metrics:
            if metric.name in names:
                raise ValueError(f"duplicate metric name: {metric.name!r}")
            names.add(metric.name)

    def evaluate(self, prediction: str, reference: str, **context: Any) -> dict[str, EvaluationResult]:
        return {metric.name: metric.evaluate(prediction, reference, **context) for metric in self.metrics}

    @property
    def supports_judge(self) -> bool:
        return True

    def answer_text(self, answer: object) -> str:
        if isinstance(answer, dict) and self.answer_field:
            answer = answer.get(self.answer_field)
        return answer if isinstance(answer, str) else ""

    def __call__(self, dataset: Dataset, decisions: Decisions, *, histories=None,
                 judge: LLMJudge | None = None, judge_with_image: bool = False) -> dict[str, Any]:
        """Return a JSON-ready report at the existing CLI and registry boundary."""
        evaluator = self if judge is None else Evaluator(
            (*self.metrics, judge), name=self.name, answer_field=self.answer_field)
        return evaluator.evaluate_dataset(dataset, decisions, judge_with_image=judge_with_image).model_dump(mode="json")

    def evaluate_dataset(self, dataset: Dataset, decisions: Decisions, *,
                         judge_with_image: bool = False) -> EvaluationReport:
        """Use each metric's own eligible turns, including missing answers and judge failures."""
        turns = {(ep.id, t.id): t for ep in dataset.episodes for t in ep.turns}
        per = {ep.id: EpisodeEvaluation() for ep in dataset.episodes}
        for eid, row, target, answer in iter_turns(dataset, decisions):
            tid = row["turn_id"]
            turn = turns[eid, tid]
            gold = self.answer_text(target.get("answer"))
            if not gold.strip():
                raise ValueError(f"missing or empty target: {eid}/{tid}")
            pred = self.answer_text(answer) if row["termination"] == "completed" else ""
            image_path = None
            if judge_with_image:
                image_path = next((dataset.folder / item.file for item in turn.evidence
                                   if item.type == "image" and item.file and (dataset.folder / item.file).is_file()), None)
            results = self.evaluate(pred, gold, question=turn.observation, image_path=image_path)
            entry = TurnEvaluation.from_row(row, results, answer_is_object=isinstance(answer, dict))
            per[eid].turns.append(entry)

        entries = [turn for episode in per.values() for turn in episode.turns]
        total = len(entries)
        aggregate = {
            "completion": RateMetric(num=sum(t.submitted for t in entries), den=total),
            "valid_answer_rate": RateMetric(num=sum(t.valid_answer for t in entries), den=total),
        }
        if self.answer_field:
            aggregate["answer_object_format"] = RateMetric(
                num=sum(t.metadata["answer_is_object"] for t in entries), den=total)
        for metric in self.metrics:
            results = [t.evaluators[metric.name] for t in entries if metric.name in t.evaluators]
            aggregate[metric.name] = RateMetric(num=sum(r.score or 0 for r in results), den=len(results))
            if isinstance(metric, LLMJudge):
                calls = [r for r in results if r.metadata.get("verdict") not in ("empty", "exact_match")]
                aggregate["llm_judge_parse_rate"] = RateMetric(
                    num=sum(r.score is not None for r in calls), den=len(calls))
        return EvaluationReport(scorer=self.name, per_episode=per, aggregate=aggregate)
