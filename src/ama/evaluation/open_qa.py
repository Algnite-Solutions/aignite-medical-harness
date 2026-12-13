"""Score normalized open answers, with optional binary questions and a text judge."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..data import Dataset, Turn
from .evaluator import Evaluator
from .base import BaseMetric, BaseScorer, Decisions
from .closed_qa_choice import ChoiceEvaluator
from .exact_match import ExactMatchEvaluator
from .metrics.llm_judge import LLMJudge
from .schemas import AggregateValue, EpisodeEvaluation, EvaluationResult, RateMetric, EvaluationReport, TurnEvaluation
from .text import normalize_answer
from .metrics.keyword_match import normalize_open_answer
from .token_f1 import TokenF1Evaluator
from .turns import iter_turns, validate_labels

SCORER = "open_qa"
DEFAULT_EVALUATORS: dict[str, BaseMetric] = {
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


class OpenQAScorer(BaseScorer):
    """Average each evaluator over all expected turns, including missing predictions."""

    name = SCORER
    supports_judge = True

    def score(
        self,
        dataset: Dataset,
        decisions: Decisions,
        *,
        histories: Mapping[str, Any] | None = None,
        evaluators: Mapping[str, BaseMetric] | None = None,
        answer_text: Callable[[object], str] | None = None,
        judge: LLMJudge | None = None,
        judge_with_image: bool = False,
    ) -> EvaluationReport:
        """Evaluate the selected metrics independently.

        Evaluator names must be distinct from the report's built-in metrics.
        For rescoring, use the dataset scorer's text extraction unless the caller
        supplies one. Only nonbinary turns enter the judge mean.
        """
        config = dataset.eval_config
        rules = config.rules if config else {}
        if answer_text is None:
            from ..scorer import REGISTRY

            source = REGISTRY.get(config.scorer) if config else None
            answer_text = source.answer_text if isinstance(source, (BaseScorer, Evaluator)) else self.answer_text
        options = validate_labels(rules["binary_choices"]) if "binary_choices" in rules else None
        active = DEFAULT_EVALUATORS if evaluators is None else evaluators
        names = [*active, "valid_answer_rate", "completion", "output_quality"]
        if options is not None:
            names.extend(("binary_accuracy", "binary_valid_choice_rate"))
            names.extend(f"open_{name}" for name in active)
        if judge is not None:
            names.extend((judge.name, "llm_judge_parse_rate"))
        for name, count in Counter(names).items():
            if count > 1:
                raise ValueError(f"duplicate metric name: {name!r}")

        evaluator = Evaluator(active.values())
        choice = ChoiceEvaluator()
        turns = {(ep.id, turn.id): turn for ep in dataset.episodes for turn in ep.turns}
        per = {ep.id: EpisodeEvaluation() for ep in dataset.episodes}
        binary, opened = [], []
        attempted = parsed = 0
        for eid, row, target, answer in iter_turns(dataset, decisions):
            tid = row["turn_id"]
            is_binary = options is not None and target.get("question_type") == "binary"
            normalize = normalize_answer if is_binary else normalize_open_answer
            raw_gold = answer_text(target.get("answer"))
            raw_pred = answer_text(answer) if row["termination"] == "completed" else ""
            gold, pred = normalize(raw_gold), normalize(raw_pred)
            if not gold:
                raise ValueError(f"empty text target: {eid}/{tid}")

            if is_binary:
                if gold not in options:
                    raise ValueError(f"invalid binary target: {eid}/{tid}")
                selected = choice.evaluate(pred, gold, options=options)
                if not selected.valid_answer:
                    pred = ""
            results = evaluator.evaluate(pred, gold)
            if is_binary:
                results["binary_accuracy"] = selected
            entry = TurnEvaluation.from_row(row, results)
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
                if judged.score is None:
                    entry.metadata["llm_judge_error"] = judged.metadata["error"]
                else:
                    parsed += 1
            entry.evaluators[judge.name] = judged
            entry.metrics[judge.name] = judged.score

        def mean(name: str, group: list[TurnEvaluation]) -> RateMetric:
            # A failed judge call retains a null score on the turn and contributes zero here.
            return RateMetric(num=sum(t.metrics[name] or 0.0 for t in group), den=len(group))

        aggregate: dict[str, AggregateValue] = {
            name: mean(name, binary + opened) for name in active
        }
        if options is not None:
            aggregate["binary_accuracy"] = mean("binary_accuracy", binary)
            aggregate["binary_valid_choice_rate"] = RateMetric(num=sum(t.valid_answer for t in binary), den=len(binary))
            aggregate.update({f"open_{name}": mean(name, opened) for name in active})
        if judge is not None:
            aggregate[judge.name] = mean(judge.name, opened)
            aggregate["llm_judge_parse_rate"] = RateMetric(num=parsed, den=attempted)
        return self._report(per, aggregate)


score_open_qa = OpenQAScorer()
