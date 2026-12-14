"""Join one reference to each expected observation, independently of tool turns."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...data import load_dataset, load_targets, validate_visible_files
from ...decisions import output_metrics
from ...trajectory import Trajectory
from ..base import BaseEvaluation, rate
from ..llm_judge import LLMJudge
from ..schemas import AnswerConfig, EvaluationResult
from .classification import ClassificationEvaluator, validate_labels
from .open_qa import OpenQAEvaluator


class CoarseLabel(BaseModel):
    """An optional auxiliary vocabulary, never an instruction to the agent or the judge."""

    model_config = ConfigDict(extra="forbid")
    answer: str
    labels: list[str]

    @model_validator(mode="after")
    def check_labels(self):
        validate_labels(self.labels, self.answer)
        return self

    def matches(self, prediction: object) -> bool:
        """Count a single unambiguous label mention, allowing modifiers in free text."""
        if not isinstance(prediction, str):
            return False
        text = " ".join(prediction.casefold().split())
        hits = [label for label in self.labels
                if re.search(r"(?<!\w)" + re.escape(label.casefold()) + r"(?!\w)", text)]
        if len(hits) != 1 or hits[0].casefold() != self.answer.casefold():
            return False
        prefix = text.partition(hits[0].casefold())[0]
        return not re.search(r"\b(?:no|not|without|ruled? out|negative for)\b[^.,;]*$", prefix)


class AnswerTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evaluator: Literal["classification", "open_qa"]
    answer: str
    labels: list[str] | None = None
    instructions_sha256: str | None = None
    coarse: CoarseLabel | None = None
    source_reference: str | None = Field(default=None, min_length=1)
    review_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_answer(self):
        if not self.answer.strip():
            raise ValueError("empty reference answer")
        if self.evaluator == "classification":
            validate_labels(self.labels or [], self.answer)
            if self.coarse or self.source_reference or self.review_flags:
                raise ValueError("reference annotations are only supported for open_qa")
        elif self.labels is not None:
            raise ValueError("open_qa does not take labels")
        return self


class AnswerEvaluation(BaseEvaluation):
    """Preflight all selected questions before making any Judge requests."""

    def __init__(self, targets: dict[str, dict[str, AnswerTarget]], *,
                 questions: dict[tuple[str, str], str | None] | None = None,
                 judge: LLMJudge | None = None, config: AnswerConfig | None = None):
        super().__init__(config or AnswerConfig())
        self.targets = targets
        self.questions = questions or {}
        self.judge = judge
        self.evaluators = {"classification": ClassificationEvaluator()}
        if judge is not None:
            self.evaluators["open_qa"] = OpenQAEvaluator(judge)

    @classmethod
    def from_run(cls, manifest: dict, config: AnswerConfig, model_config: Path, timeout: float, *,
                 judge_model=None, targets_file: Path | None = None):
        folder = Path(manifest["dataset_dir"])
        dataset = load_dataset(folder)
        validate_visible_files(dataset, check_files=False)
        references = load_targets(targets_file or folder / "targets.jsonl")
        episodes = {ep.id: ep for ep in dataset.episodes}
        if references.keys() - episodes.keys():
            raise ValueError("unknown target episode")
        prompt_hash = manifest.get("output_protocol", {}).get("prompt_sha256", {}).get("instructions")
        targets, questions = {}, {}
        needs_judge = False
        for eid in manifest["episode_ids"]:
            episode = episodes.get(eid)
            expected = manifest["expected_turns"][eid]
            if episode is None or [t.id for t in episode.turns] != expected:
                raise ValueError("expected turns do not match inference manifest")
            if eid not in references or references[eid].turns.keys() != set(expected):
                raise ValueError(f"missing or unknown target observation in {eid}")
            targets[eid] = {}
            for turn in episode.turns:
                target = AnswerTarget.model_validate(references[eid].turns[turn.id])
                if target.instructions_sha256 is not None and target.instructions_sha256 != prompt_hash:
                    raise ValueError("target instructions do not match the inference prompt")
                targets[eid][turn.id] = target
                questions[eid, turn.id] = turn.observation
                needs_judge |= target.evaluator == "open_qa"

        judge = None
        if needs_judge:
            if not config.judge_model:
                raise ValueError("open_qa requires answer.judge_model")
            judge = LLMJudge.from_config(config, model_config, timeout, model=judge_model)
        return cls(targets, questions=questions, judge=judge, config=config)

    def snapshot(self) -> dict:
        return self.judge.snapshot() if self.judge else {}

    def report_extras(self, trajectories: list[Trajectory], manifest: dict) -> dict:
        rows = []
        for trajectory in trajectories:
            decisions = {d.turn_id: d for d in trajectory.decisions}
            for obs, row in trajectory.metadata["observations"].items():
                rows.append({**row, "decision": decisions.get(obs)})
        return {"output_quality": output_metrics(rows, manifest.get("output_contract_version"))}

    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        eid = trajectory.episode_id
        decisions = {d.turn_id: d for d in trajectory.decisions}
        targets = self.targets[eid]
        observations = trajectory.metadata.get("observations")
        if observations is None:
            observations = {obs: {"termination": "completed" if obs in decisions else "not_executed"}
                            for obs in targets}
        if targets.keys() != observations.keys() or decisions.keys() - targets.keys():
            raise ValueError("target observations do not match trajectory")
        last_call = {turn.observation_id: turn.turn_index for turn in trajectory.turns}
        results = []
        for obs, row in observations.items():
            target = targets[obs]
            decision = decisions.get(obs)
            submitted = decision is not None and row["termination"] == "completed"
            evaluator = self.evaluators.get(target.evaluator)
            if evaluator is None:
                raise ValueError(f"missing evaluator for {target.evaluator}")
            prediction = decision.answer if submitted else None
            candidate = prediction
            if (target.evaluator == "open_qa" and self.config.task == "diagnosis"
                    and isinstance(prediction, str) and prediction.strip()):
                candidate = json.dumps({"diagnosis": prediction, "reasoning_summary": decision.reasoning_summary},
                                       ensure_ascii=False)
            result = evaluator.evaluate(
                candidate, target.answer,
                episode_id=eid, observation_id=obs, turn_index=last_call.get(obs) if submitted else None,
                labels=target.labels, question=self.questions.get((eid, obs)),
            )
            if target.coarse:
                result.metrics["coarse_label_match"] = target.coarse.matches(prediction)
            if target.review_flags:
                result.metadata["reference_review_flags"] = target.review_flags
            result.metrics["submitted"] = submitted
            result.metadata["termination"] = row["termination"]
            results.append(result)
        return results

    def summarize(self, group: list[EvaluationResult]) -> dict:
        metrics = super().summarize(group)
        n = len(group)
        metrics.update(completion=rate(sum(r.metrics["submitted"] for r in group), n),
                       valid_answer_rate=rate(sum(r.metrics["valid_answer"] for r in group), n))
        if group[0].evaluator == "classification":
            metrics["accuracy"] = metrics.pop("score")
        elif self.judge is not None:
            attempts = [r for r in group if r.metrics["valid_answer"]]
            judged = [r for r in attempts if r.score is not None]
            metrics.update(judge_prompt=self.judge.mode,
                           judge_errors=len(attempts) - len(judged),
                           judge_parse_rate=rate(len(judged), len(attempts)),
                           verdict_counts=dict(Counter(r.metadata["verdict"] for r in judged)))
            coarse = [r.metrics["coarse_label_match"] for r in group if "coarse_label_match" in r.metrics]
            if coarse:
                metrics["coarse_label_accuracy"] = rate(sum(coarse), len(coarse))
            metrics["references_for_review"] = sum(bool(r.metadata.get("reference_review_flags")) for r in group)
            diagnosis_only = self.config.task == "diagnosis_only" or (self.config.task == "qa" and coarse)
            if diagnosis_only and self.judge.mode == "rubric":
                metrics["diagnosis_only_accuracy"] = rate(
                    sum(r.metadata.get("verdict") == "correct" for r in group),
                    sum(r.score is not None for r in group))
            levels = Counter(r.metadata["risk_level"] for r in judged if "risk_level" in r.metadata)
            if levels:
                metrics["risk_level_counts"] = dict(levels)
        return metrics
