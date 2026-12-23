"""Replay diagnostic confidence at the evidence states of a saved run."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ...model import Model
from ...trajectory import Trajectory
from ..base import BaseEvaluation
from ..schemas import ConfidenceConfig, EvaluationResult
from . import prompts
from .checkpoints import Checkpoint, iter_checkpoints
from .estimators import (
    OUTSIDE_TOP_K_SCORE, VOTES, BaseSufficiencyEstimator, ConsistencyPSufficient, LogitPSufficient,
    Measurement, VerbalizedTop1, generate_diagnosis, sampling_options,
)


class ConfidenceEvaluation(BaseEvaluation):
    """Measure the run model on recorded evidence, independently of Answer."""

    def __init__(self, config: ConfidenceConfig | None = None, *, model: Model | None = None) -> None:
        super().__init__(config or ConfidenceConfig())
        self.model = model
        self.sufficiency_estimators: list[BaseSufficiencyEstimator] = []
        if model is not None:
            if model.config.get("max_top_logprobs"):
                self.sufficiency_estimators.append(LogitPSufficient(model))
            self.sufficiency_estimators.append(ConsistencyPSufficient(model))
            self.verbalized = VerbalizedTop1(model)

    @classmethod
    def from_run(cls, manifest: dict, config: ConfidenceConfig, model_config: Path, timeout: float,
                 *, judge_model: Model | None = None) -> ConfidenceEvaluation:
        """Resolve the original agent alias in the local registry without opening the dataset."""
        if config.method == "online":
            return cls(config)
        alias = manifest["model"]
        if config.judge_model and config.judge_model != alias:
            raise ValueError("confidence uses the run model, omit confidence.judge_model")
        if judge_model is None:
            judge_model = Model.from_config(alias, model_config, timeout=timeout)
            recorded = manifest.get("model_config", {}).get("model")
            if recorded and judge_model.config["model"] != recorded:
                raise ValueError("confidence model alias no longer resolves to the recorded model")
        return cls(config, model=judge_model)

    def snapshot(self) -> dict:
        """Record the active measurements and prompt identity without credentials or case data."""
        if self.model is None:
            return {}
        config = self.model.config
        templates = {"system": prompts.SYSTEM, "diagnosis": prompts.DIAGNOSIS,
                     "sufficient": prompts.SUFFICIENT, "verbalized_top1": prompts.VERBALIZED_TOP1}
        digest = hashlib.sha256(json.dumps(templates, sort_keys=True).encode()).hexdigest()
        count = config.get("max_top_logprobs")
        settings = {key: config[key] for key in (
            "model", "api", "top_p", "top_k", "min_p", "max_tokens", "max_output_tokens",
            "reasoning_effort", "presence_penalty", "repetition_penalty",
        ) if key in config}
        return {
            **settings, "prompts": templates, "prompt_sha256": digest,
            "enabled_estimators": [e.name for e in self.sufficiency_estimators] + [self.verbalized.name],
            "skipped_estimators": {} if count else {LogitPSufficient.name: "logprobs_not_declared"},
            "top_logprobs": count, "votes": VOTES,
            **({"logit_outside_top_k_score": OUTSIDE_TOP_K_SCORE} if count else {}),
            "sampling": sampling_options(self.model), "vote_sampling": sampling_options(self.model, vote=True),
        }

    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        """Emit one row per enabled estimator and checkpoint, in trajectory order."""
        if self.config.method == "online":
            raise NotImplementedError("online confidence requires recorded beliefs")
        if self.model is None:
            raise ValueError("post-hoc confidence requires the run model")
        results = []
        for state in iter_checkpoints(trajectory):
            for name, measurement in self._evaluate_checkpoint(state).items():
                results.append(EvaluationResult(
                    episode_id=trajectory.episode_id, observation_id=state.observation_id,
                    turn_index=state.turn_index, dimension="confidence", evaluator=name,
                    score=measurement.score, metrics=measurement.metrics, metadata=measurement.metadata,
                ))
        return results

    def _evaluate_checkpoint(self, state: Checkpoint) -> dict[str, Measurement]:
        if state.error:
            return {e.name: Measurement.missing(state.error)
                    for e in [*self.sufficiency_estimators, self.verbalized]}

        diagnosis = generate_diagnosis(self.model, state.evidence)
        measurements = {}
        for estimator in self.sufficiency_estimators:
            if diagnosis:
                result = estimator.evaluate(state.evidence, diagnosis)
                measurements[estimator.name] = Measurement(
                    result.score, result.metrics, {"diagnosis": diagnosis, **result.metadata})
            else:
                measurements[estimator.name] = Measurement.missing("missing_diagnosis")
        measurements[self.verbalized.name] = self.verbalized.evaluate(state.evidence)
        return measurements
