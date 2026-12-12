"""Score normalized open answers, with optional binary questions and a text judge."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..data import Dataset, Turn
from .base import BaseEvaluator, BaseScorer, Decisions
from .closed_qa_choice import ChoiceEvaluator
from .exact_match import ExactMatchEvaluator
from .llm_judge import LLMJudge
from .schemas import AggregateValue, EpisodeEvaluation, EvaluationResult, RateMetric, ScorerReport, TurnEvaluation
from .text import normalize_answer, normalize_open_answer
from .token_f1 import TokenF1Evaluator
from .turns import iter_turns, validate_labels

SCORER = "open_qa"
DEFAULT_EVALUATORS: dict[str, BaseEvaluator] = {
    "exact_match": ExactMatchEvaluator(),
    "token_f1": TokenF1Evaluator(),
}


def _first_image_path(folder: Path, turn: Turn) -> Path | None:
    for evidence in turn.evidence:
        if evidence.type == "image" and evidence.file:
            candidate = folder / evidence.file
            if candidate.is_file():
                return candidate
    return None


def _answer_text(answer: object, field: str | None) -> str:
    """Project only the requested text field. Never send a whole answer object to a judge."""
    if field and isinstance(answer, dict):
        if field == "label" and set(answer) != {"label"}:
            return ""
        answer = answer.get(field)
    return answer if isinstance(answer, str) else ""


class OpenQAScorer(BaseScorer):
    """Average each evaluator over all expected turns, including missing predictions."""

    name = SCORER
    primary_metric = "exact_match"
    supports_judge = True

    def score(
        self,
        dataset: Dataset,
        decisions: Decisions,
        *,
        histories: Mapping[str, Any] | None = None,
        evaluators: Mapping[str, BaseEvaluator] | None = None,
        primary_metric: str | None = None,
        judge: LLMJudge | None = None,
        judge_with_image: bool = False,
    ) -> ScorerReport:
        """Use exact match by default. Custom sets without it must name their primary metric.

        Only nonbinary turns enter the judge mean.
        """
        config = dataset.eval_config
        rules = config.rules if config else {}
        # An explicit --scorer open_qa can rescore structured diagnoses without rewriting targets.
        field = {"mimic_cdm": "diagnosis", "classification_top1": "label"}.get(config.scorer) if config else None
        options = validate_labels(rules["binary_choices"]) if "binary_choices" in rules else None
        active = DEFAULT_EVALUATORS if evaluators is None else evaluators
        primary = self.primary_metric if primary_metric is None else primary_metric
        if primary not in active:
            raise ValueError(f"primary_metric {primary!r} must name an active evaluator")
        choice = ChoiceEvaluator()
        turns = {(ep.id, turn.id): turn for ep in dataset.episodes for turn in ep.turns}
        per = {ep.id: EpisodeEvaluation() for ep in dataset.episodes}
        binary, opened = [], []
        attempted = parsed = 0
        for eid, row, target, answer in iter_turns(dataset, decisions):
            tid = row["turn_id"]
            is_binary = options is not None and target.get("question_type") == "binary"
            normalize = normalize_answer if is_binary else normalize_open_answer
            raw_gold = _answer_text(target.get("answer"), field)
            raw_pred = _answer_text(answer, field) if row["termination"] == "completed" else ""
            gold, pred = normalize(raw_gold), normalize(raw_pred)
            if not gold:
                raise ValueError(f"empty text target: {eid}/{tid}")

            if is_binary:
                if gold not in options:
                    raise ValueError(f"invalid binary target: {eid}/{tid}")
                selected = choice.evaluate(pred, gold, options=options)
                if not selected.valid_answer:
                    pred = ""
            results = {name: evaluator.evaluate(pred, gold) for name, evaluator in active.items()}
            if is_binary:
                results["binary_accuracy"] = selected
            entry = TurnEvaluation.from_row(row, primary, results)
            per[eid].turns.append(entry)
            if is_binary:
                entry.metadata["question_type"] = "binary"
                binary.append(entry)
                continue

            opened.append(entry)
            if judge is None:
                continue
            # Skip the model on blank and exact answers. Preserve raw text for all other calls.
            if not pred or pred == gold:
                score = float(bool(pred))
                judged = EvaluationResult(
                    score=score, valid_answer=bool(pred), metrics={judge.name: score},
                    metadata={"verdict": "exact_match" if pred else "empty"},
                )
            else:
                turn = turns[eid, tid]
                image_path = _first_image_path(dataset.folder, turn) if judge_with_image else None
                attempted += 1
                try:
                    judged = judge.evaluate(raw_pred, raw_gold, question=turn.observation, image_path=image_path)
                except (ValueError, RuntimeError, OSError) as exc:
                    entry.metrics[judge.name] = None
                    entry.metadata["llm_judge_error"] = f"{type(exc).__name__}: {exc}"
                    continue
                parsed += 1
            entry.evaluators[judge.name] = judged
            entry.metrics[judge.name] = judged.score

        def mean(name: str, group: list[TurnEvaluation]) -> RateMetric:
            # A failed judge call retains a null score on the turn and contributes zero here.
            return RateMetric(num=sum(t.metrics[name] or 0.0 for t in group), den=len(group))

        aggregate: dict[str, AggregateValue] = {
            name: mean(name, binary + opened) for name in active if name != primary
        }
        if options is not None:
            aggregate["binary_accuracy"] = mean("binary_accuracy", binary)
            aggregate["binary_valid_choice_rate"] = RateMetric(num=sum(t.valid_answer for t in binary), den=len(binary))
            aggregate.update({f"open_{name}": mean(name, opened) for name in active})
        if judge is not None:
            aggregate[judge.name] = mean(judge.name, opened)
            aggregate["llm_judge_parse_rate"] = RateMetric(num=parsed, den=attempted)
        return self._report(per, aggregate, primary_metric=primary)


score_open_qa = OpenQAScorer()
