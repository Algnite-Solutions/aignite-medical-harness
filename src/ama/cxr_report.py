"""Offline findings scoring with AutoMedBench's lightweight report metrics.

AMA Decisions and evaluator-only references feed the upstream format checker
and pair metrics. Invalid outputs score zero. No model API calls are made.
"""
from __future__ import annotations

import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from pydantic import computed_field

from ._vendor.automedbench_report.format_checker import check_report_file
from ._vendor.automedbench_report.report_scorer import score_report_pair
from .data import Dataset
from .evaluation import BaseScorer, EpisodeEvaluation, EvaluationResult, RateMetric, ScorerReport, TurnEvaluation
from .evaluation.base import Decisions
from .evaluation.turns import expected_rows

SCORER = "mimic_cxr_automedbench_v1"
PRIMARY_METRIC = "case_mean_score"
REVISION = "a4e64e5502c728cee744edce2b596000fcd60fdd"
LIMITS = {"min_chars": 40, "max_chars": 8000, "min_alpha_chars": 20}


class _CaseMean(RateMetric):
    """Both CXR protocols round the mean to four places after summing case scores."""

    @computed_field
    @property
    def value(self) -> float | None:
        return round(self.num / self.den, 4) if self.den else None


class CXRReportScorer(BaseScorer):
    """Average 70% observation F1 and 30% ROUGE-L across all expected cases."""

    name = SCORER
    primary_metric = PRIMARY_METRIC

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Invalid reports get zero, even when both label sets are empty."""
        per_episode = {ep.id: EpisodeEvaluation() for ep in dataset.episodes}
        cases = []
        with tempfile.TemporaryDirectory(prefix="ama-cxr-score-") as temp:
            for eid, row, reference, text in report_rows(dataset, decisions):
                pred_path = Path(temp) / f"case-{len(cases):06d}.txt"
                if text is not None:
                    pred_path.write_text(text, encoding="utf-8")
                checked = check_report_file(pred_path, **LIMITS)
                valid = checked["valid"]
                pair = score_report_pair(reference, text or "")
                turn = _case_turn(
                    row, valid, "observation_f1", pair["observation_f1"], pair["report_similarity"],
                    metric_backend="lightweight", report_format_errors=checked["errors"],
                    report_char_count=checked["char_count"],
                )
                turn.metrics["label_exact_match"] = float(pair["label_exact_match"]) if valid else 0.0
                per_episode[eid].turns.append(turn)
                cases.append(turn)

        rate = _case_mean(cases)
        valid_cases = [c for c in cases if c.valid_answer]
        complete = len(valid_cases) == len(cases)
        observation = _mean([c.metrics["observation_f1"] for c in cases])
        rouge = _mean([c.metrics["rouge_l_f1"] for c in cases])
        report = self._report(per_episode, {
            "backend": "lightweight", "cases_total": len(cases), "valid_reports": len(valid_cases),
            "report_completion_rate": len(valid_cases) / len(cases),
            "submission_format_valid": complete,
            "mean_observation_f1": observation, "mean_rouge_l_f1": rouge,
            "valid_case_mean_score": _mean([c.primary_score for c in valid_cases]),
            "valid_mean_observation_f1": _mean([c.metrics["observation_f1"] for c in valid_cases]),
            "valid_mean_rouge_l_f1": _mean([c.metrics["rouge_l_f1"] for c in valid_cases]),
            "complete_submission_score": (round(0.7 * observation + 0.3 * rouge, 4)
                                          if complete else 0.0),
        }, primary_rate=rate)
        report.protocol = {
            "repository": "https://github.com/AutoMedBench/AutoMedBench",
            "revision": REVISION,
            "active_backend": "lightweight", "report_format_limits": LIMITS,
            "lightweight_weights": {"observation_f1": 0.7, "rouge_l_f1": 0.3},
            "primary_diagnostic_policy": "invalid/missing AMA outputs score zero per case; all expected cases remain",
            "complete_submission_policy": "score zero unless all reports pass upstream format checks",
            "observation_labels": "12 rule-derived text labels, not CheXbert or RadGraph",
            "official_leaderboard_result": False,
        }
        return report


def _mean(values):
    return round(sum(values) / len(values), 4) if values else None


def _case_mean(cases: list[TurnEvaluation]) -> RateMetric:
    if not cases:
        raise ValueError("no expected turns to score")
    return _CaseMean(num=sum(c.primary_score for c in cases), den=len(cases))


def _case_turn(
    row: dict[str, Any], valid: bool, f1_name: str, f1: float, rouge: float, **metadata: Any,
) -> TurnEvaluation:
    score = round(0.7 * f1 + 0.3 * rouge, 4) if valid else 0.0
    result = EvaluationResult(score=score, valid_answer=valid, metrics={PRIMARY_METRIC: score})
    turn = TurnEvaluation.from_row(row, PRIMARY_METRIC, {PRIMARY_METRIC: result}, **metadata)
    turn.metrics[f1_name] = f1 if valid else 0.0
    turn.metrics["rouge_l_f1"] = rouge if valid else 0.0
    return turn


def report_rows(
    dataset: Dataset, decisions: Decisions,
) -> Iterator[tuple[str, dict[str, Any], str, str | None]]:
    """Read only saved Decisions and evaluator targets, never raw model messages."""
    for episode in dataset.episodes:
        target = dataset.targets.get(episode.id)
        for row in expected_rows(episode, decisions):
            answer = target.turns.get(row["turn_id"], {}).get("answer") if target else None
            reference = answer.get("findings") if isinstance(answer, dict) else None
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"missing reference findings: {episode.id}/{row['turn_id']}")
            decision = row.get("decision")
            answer = decision.get("answer") if isinstance(decision, dict) else None
            text = answer.get("findings") if isinstance(answer, dict) else None
            text = text if isinstance(text, str) and row["termination"] == "completed" else None
            yield episode.id, row, reference, text
