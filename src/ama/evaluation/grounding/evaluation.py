"""Two-stage grounding of submitted reasoning against cited evidence."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

from ...data import Decision
from ...trajectory import Trajectory
from ..base import BaseEvaluation
from ..llm_judge import LLMJudge, grading_prompt
from ..schemas import EvaluationResult, GroundingConfig
from .evidence import cited_records, extract_evidence
from .judgments import Extraction, call, locate, verify
from .metrics import decision_metrics, summarize_targets, trajectory_score


class GroundingEvaluation(BaseEvaluation):
    def __init__(self, config: GroundingConfig | None = None, *, judge: LLMJudge | None = None) -> None:
        super().__init__(config or GroundingConfig())
        self.judge = judge
        self.extractor_prompt = grading_prompt("grounding_extractor")
        if judge is not None:
            complete = getattr(judge.model, "complete", judge.model)
            try:
                inspect.signature(complete).bind([], response_format=None)
            except (TypeError, ValueError) as exc:
                raise ValueError("Grounding requires a chat judge with response_format support") from exc

    @classmethod
    def from_run(
        cls, manifest: dict, config: GroundingConfig, model_config: Path, timeout: float, *, judge_model=None
    ) -> GroundingEvaluation:
        judge = LLMJudge.from_config(config, model_config, timeout, model=judge_model)
        return cls(config, judge=judge)

    def snapshot(self) -> dict:
        if self.judge is None:
            return {}
        return {
            **self.judge.snapshot(),
            "max_retries": 0,
            "extractor_prompt": self.extractor_prompt,
            "extractor_prompt_sha256": hashlib.sha256(self.extractor_prompt.encode()).hexdigest(),
        }

    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        if self.judge is None:
            raise ValueError("missing judge_model")
        if self.judge.prompt_key != "grounding_verifier":
            raise ValueError("a grounding judge is required")
        decisions = {d.turn_id: d for d in trajectory.decisions}
        last = {t.observation_id: t.turn_index for t in trajectory.turns}
        observations = trajectory.metadata.get("observations")
        if observations is None:
            observations = {
                obs: {"termination": "completed" if obs in decisions else "not_executed"}
                for obs in dict.fromkeys([*last, *decisions])
            }
        if decisions.keys() - observations.keys():
            raise ValueError("decision observations do not match trajectory")
        rows = [
            self._decision(trajectory, obs, row.get("termination"), decisions.get(obs), last.get(obs))
            for obs, row in observations.items()
        ]
        score = trajectory_score(rows)
        for result in rows:
            result.metadata["trajectory_score"] = score
        return rows

    def _decision(
        self,
        trace: Trajectory,
        obs: str,
        termination: str | None,
        decision: Decision | None,
        turn: int | None,
    ) -> EvaluationResult:
        model = self.judge.model
        targets = []
        meta = {
            "run_id": trace.run_id,
            "termination": termination,
            "targets": targets,
            "skipped": [],
        }
        if decision is None or termination != "completed":
            meta["skip_reason"] = "no_submission"
        elif not (text := decision.reasoning_summary).strip():
            meta["skip_reason"] = "empty_summary"
        elif "<target>" in text or "</target>" in text:
            meta["grounding_error"] = "reserved_marker"
        else:
            view = extract_evidence(trace, obs, turn, decision.citations)
            if view.error:
                meta["grounding_error"] = view.error
            else:
                try:
                    records, mapping, images = cited_records(trace, view)
                    meta.update(
                        images=images,
                        record_count=len(records),
                        unresolved_citation_ids=sorted(
                            set(view.cited_ids) - set(mapping.values()) - set(images)
                        ),
                    )
                    extraction = call(
                        model, "components_typed", self.extractor_prompt, text, Extraction, meta
                    )
                    targets, skipped, starts = locate(text, extraction.components)
                    meta.update(targets=targets, skipped=skipped, block_starts=starts)
                    if not targets:
                        meta["grounding_error"] = "no_located_targets"
                except (KeyError, TypeError, ValueError, RuntimeError, OSError) as exc:
                    meta["grounding_error"] = type(exc).__name__
                for target in targets:
                    try:
                        verify(model, self.judge.system_prompt, text, target, records, mapping)
                    except (ValueError, RuntimeError, OSError, TypeError) as exc:
                        target.update(issue=type(exc).__name__, gated_support=None)
        metrics = decision_metrics(targets, meta["skipped"])
        n = metrics["scored_facts"]
        if metrics["invalid"]:
            meta["grounding_error"] = "invalid_verification"
        elif targets and not n:
            meta["skip_reason"] = "all_deferred"
        return EvaluationResult(
            episode_id=trace.episode_id,
            observation_id=obs,
            turn_index=turn,
            dimension="grounding",
            evaluator="evidence_grounding",
            score=metrics["supported_facts"] / n if n and not metrics["invalid"] else None,
            metrics=metrics,
            metadata=meta,
        )

    def summarize(self, group: list[EvaluationResult]) -> dict:
        return summarize_targets(group)
