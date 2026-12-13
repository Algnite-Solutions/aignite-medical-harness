"""Apply a set of independent metrics to the same prediction."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from ..data import Dataset, Episode, Turn
from .base import BaseMetric, Decisions
from .metrics.classification import Classification, normalize_answer
from .metrics.llm_judge import LLMJudge
from .schemas import EpisodeEvaluation, EvaluationReport, EvaluationResult, RateMetric, TurnEvaluation


def expected_rows(episode: Episode, decisions: Decisions) -> list[dict[str, Any]]:
    """Missing/failed answers remain in the expected-turn denominator."""
    indexed = {row["turn_id"]: row for row in decisions.get(episode.id, [])}
    return [{"turn_id": turn.id, "decision": None, "termination": "not_executed",
             "model_calls": 0, "usage": None, "duration_ms": 0,
             **indexed.get(turn.id, {})} for turn in episode.turns]


def iter_turns(
    dataset: Dataset, decisions: Decisions,
) -> Iterator[tuple[str, Turn, dict[str, Any], dict[str, Any], object]]:
    """Match each prediction to one expected turn and keep missing predictions."""
    if decisions.keys() - {episode.id for episode in dataset.episodes}:
        raise ValueError("unknown prediction episode")
    for episode in dataset.episodes:
        expected = {turn.id for turn in episode.turns}
        seen = set()
        for row in decisions.get(episode.id, []):
            turn = row.get("turn_id")
            if not isinstance(turn, str) or turn not in expected or turn in seen:
                raise ValueError(f"duplicate or unknown prediction turn: {episode.id}")
            seen.add(turn)
        target = dataset.targets.get(episode.id)
        for item, row in zip(episode.turns, expected_rows(episode, decisions), strict=True):
            turn = row["turn_id"]
            if target is None or turn not in target.turns:
                raise ValueError(f"missing target: {episode.id}/{turn}")
            decision = row["decision"]
            answer = decision.get("answer") if isinstance(decision, dict) else None
            yield episode.id, item, row, target.turns[turn], answer


def _first_image(folder: Path, turn: Turn) -> Path | None:
    for item in turn.evidence:
        if item.type == "image" and item.file:
            path = folder / item.file
            if path.is_file():
                return path
    return None


class Evaluator:
    """Each metric contributes one named result, irrespective of ordering."""

    def __init__(
        self, metrics: Iterable[BaseMetric], *, name: str = "custom",
        answer_field: str | None = None, binary_metric: Classification | None = None,
    ):
        """For mixed QA, route only Yes/No turns to the optional binary metric."""
        self.binary_metric = binary_metric
        self.name = name
        self.answer_field = answer_field
        self.metrics = tuple(metrics)
        names = {"completion", "valid_answer_rate", "output_quality", "answer_object_format",
                 "llm_judge_parse_rate", "binary_valid_choice_rate"}
        if binary_metric:
            names.add(binary_metric.name)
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
        return not any(isinstance(metric, Classification) for metric in self.metrics)

    @staticmethod
    def _text(answer: object, field: str | None) -> str:
        if isinstance(answer, dict) and field:
            if field != "diagnosis" and set(answer) != {field}:
                return ""
            answer = answer.get(field)
        return answer if isinstance(answer, str) else ""

    def __call__(self, dataset: Dataset, decisions: Decisions, *, histories=None,
                 judge: LLMJudge | None = None, judge_with_image: bool = False) -> dict[str, Any]:
        """Return a JSON-ready report at the existing CLI and registry boundary."""
        evaluator = self if judge is None else Evaluator(
            (*self.metrics, judge), name=self.name, answer_field=self.answer_field, binary_metric=self.binary_metric)
        return evaluator.evaluate_dataset(dataset, decisions, judge_with_image=judge_with_image).model_dump(mode="json")

    def evaluate_dataset(self, dataset: Dataset, decisions: Decisions, *,
                         judge_with_image: bool = False) -> EvaluationReport:
        """Use each metric's own eligible turns, including missing answers and judge failures."""
        rules = dataset.eval_config.rules if dataset.eval_config else {}
        per = {ep.id: EpisodeEvaluation() for ep in dataset.episodes}
        groups: dict[str, list[EvaluationResult]] = {m.name: [] for m in self.metrics}
        binary = self.binary_metric
        if binary and "binary_choices" in rules:
            groups.setdefault(binary.name, [])

        for eid, turn, row, target, answer in iter_turns(dataset, decisions):
            reference = target.get("answer")
            field = self.answer_field
            if not field and isinstance(reference, dict) and len(reference) == 1:
                field = next(iter(reference))
            gold = self._text(reference, field)
            if not gold.strip():
                raise ValueError(f"missing or empty target: {eid}/{turn.id}")
            raw = self._text(answer, field)
            pred = raw if row["termination"] == "completed" else ""
            is_binary = target.get("question_type") in ("binary", "closed_yes_no") or (
                target.get("answer_type") == "CLOSED" and normalize_answer(gold) in ("yes", "no"))
            if binary and is_binary:
                result = binary.evaluate(normalize_answer(pred), normalize_answer(gold),
                                         options=rules.get("binary_choices", ("yes", "no")))
                results = {binary.name: result}
            else:
                image_path = _first_image(dataset.folder, turn) if judge_with_image else None
                results = self.evaluate(pred, gold, question=turn.observation, image_path=image_path,
                                        options=target.get("options", rules.get("labels")))
            for name, result in results.items():
                groups.setdefault(name, []).append(result)
            entry = TurnEvaluation.from_row(row, results, answer_is_object=isinstance(answer, dict) and bool(raw.strip()))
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
        for name, group in groups.items():
            aggregate[name] = RateMetric(num=sum(r.score or 0 for r in group), den=len(group))
            if binary and name == binary.name:
                aggregate["binary_valid_choice_rate"] = RateMetric(
                    num=sum(r.valid_answer for r in group), den=len(group))
            if name == LLMJudge.name:
                calls = [r for r in group if r.metadata.get("verdict") not in ("empty", "exact_match")]
                aggregate["llm_judge_parse_rate"] = RateMetric(
                    num=sum(r.score is not None for r in calls), den=len(calls))
        return EvaluationReport(scorer=self.name, per_episode=per, aggregate=aggregate)
