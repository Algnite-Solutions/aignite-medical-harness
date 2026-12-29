"""Grounding for atomic clinical claims in a single-agent trajectory."""
from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from time import monotonic

from ...data import Decision
from ...trajectory import Trajectory
from ..base import BaseEvaluation
from ..llm_judge import LLMJudge
from ..schemas import EvaluationResult, GroundingConfig
from . import targets
from .evidence import EvidenceView, build_statement_units, extract_evidence, judge_payload
from .exams import exam_inventory, link_facts
from .judgments import VERDICTS, grounding_format, parse_grounding_units
from .metrics import decision_metrics, error_profile, summarize_grounding, trajectory_score

EVALUATOR_NAME = "evidence_grounding"
PROTOCOL = "received_atomic_v0"
UNIT_VERDICTS = (*VERDICTS, "not_applicable")


class GroundingEvaluation(BaseEvaluation):
    """Evaluate submitted decisions using the configured evidence and scoring protocol."""

    def __init__(self, config: GroundingConfig | None = None, *, judge: LLMJudge | None = None) -> None:
        super().__init__(config or GroundingConfig())
        self.judge = judge
        if self.config.protocol == targets.PROTOCOL and not self.config.structured_output:
            raise ValueError("cited_target_v1 requires structured_output=true")
        if self.config.structured_output and judge is not None:
            complete = getattr(judge.model, "complete", judge.model)
            try:
                inspect.signature(complete).bind([], response_format=None)
            except (TypeError, ValueError) as exc:
                raise ValueError("structured_output requires a chat judge with response_format support") from exc

    @classmethod
    def from_run(cls, manifest: dict, config: GroundingConfig, model_config: Path, timeout: float,
                 *, judge_model=None) -> GroundingEvaluation:
        judge = LLMJudge.from_config(config, model_config, timeout, model=judge_model)
        return cls(config, judge=judge)

    def snapshot(self) -> dict:
        if self.judge is None:
            return {}
        if self.config.protocol == targets.PROTOCOL:
            identity = self.judge.snapshot()
            for key in ("grading_prompt", "prompt_sha256", "scoring_policy", "prompt"):
                identity.pop(key, None)
            return {**identity, "protocol": targets.PROTOCOL, "max_retries": 0,
                    "structured_output": True, "extractor": targets.EXTRACT, "verifier": targets.VERIFY}
        return {**self.judge.snapshot(), "protocol": PROTOCOL, "max_retries": 0,
                "structured_output": self.config.structured_output}

    def _judge(self, decision: Decision, units: list[dict], view: EvidenceView, meta: dict) -> list[dict]:
        assert self.judge is not None
        messages = self.judge.payload_messages(judge_payload(decision, units, view))
        encoded = json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
        meta["request_sha256"] = hashlib.sha256(encoded).hexdigest()
        complete = getattr(self.judge.model, "complete", self.judge.model)
        options = {}
        if self.config.structured_output:
            schema = grounding_format(units, view)
            options["response_format"] = schema
            encoded_format = json.dumps(schema, ensure_ascii=False, sort_keys=True).encode()
            meta["format_sha256"] = hashlib.sha256(encoded_format).hexdigest()
        start = monotonic()
        try:
            response = complete(messages, **options)
        except (ValueError, RuntimeError, OSError) as exc:
            # Exception bodies can contain secrets or patient data.
            transport = getattr(exc, "transport_error", None)
            timed_out = isinstance(exc, TimeoutError) or transport == "TimeoutError"
            meta["judge_error"] = "timeout" if timed_out else type(exc).__name__
            return []
        finally:
            meta["elapsed_s"] = round(monotonic() - start, 4)

        raw = response.get("content") if isinstance(response, dict) else response
        if not isinstance(raw, str):
            meta["judge_error"] = "empty_response"
            return []
        try:
            return parse_grounding_units(raw, units, view.evidence)
        except json.JSONDecodeError as exc:
            meta.update(judge_error="invalid_json", line=exc.lineno, column=exc.colno)
        except ValueError as exc:
            # Only the parser's fixed messages are safe to include in assessment files.
            meta.update(judge_error="invalid_schema", judge_issue=str(exc))
        return []

    def evaluate(self, trajectory: Trajectory) -> list[EvaluationResult]:
        if self.judge is None:
            raise ValueError("missing judge_model")
        if self.judge.prompt_key != "grounding":
            raise ValueError("a grounding judge is required")
        decisions = {d.turn_id: d for d in trajectory.decisions}
        last = {t.observation_id: t.turn_index for t in trajectory.turns}
        observations = trajectory.metadata.get("observations")
        if observations is None:
            observations = {obs: {"termination": "completed" if obs in decisions else "not_executed"}
                            for obs in dict.fromkeys([*last, *decisions])}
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

    def _decision(self, trace: Trajectory, obs: str, termination: str | None,
                  decision: Decision | None, turn: int | None) -> EvaluationResult:
        if self.config.protocol == targets.PROTOCOL:
            return targets.evaluate_target(self.judge.model, trace, obs, termination, decision, turn)
        submitted = decision is not None and termination == "completed"
        meta = {"run_id": trace.run_id, "protocol": PROTOCOL, "termination": termination}
        words, units, judged, exams = 0, [], [], {}
        view = EvidenceView(obs, turn, [], [], [], [])
        if decision is None or not submitted:
            meta["skip_reason"] = "no_submission"
        else:
            units, words = build_statement_units(decision.answer, decision.reasoning_summary)
            view = extract_evidence(trace, obs, turn, decision.citations)
            exams = exam_inventory(view)
            if view.error:
                meta["grounding_error"] = view.error
            elif not units:
                meta["skip_reason"] = "empty_response"
            else:
                judged = self._judge(decision, units, view, meta)
            link_facts(exams, judged, decision.reasoning_summary + "\n" + str(decision.answer or ""))

        metrics = decision_metrics(judged, words)
        used = sorted({ref for u in judged for f in u["facts"] if f["verdict"] == "supported"
                       for ref in f["evidence_refs"]}, key=lambda ref: int(ref[1:]))
        metrics.update(
            submitted=submitted, valid_submission=bool(units), input_sentences=len(units),
            evidence_messages=len(view.evidence), used_evidence_messages=len(used),
            released_evidence_ids=len(view.released_ids), cited_evidence_ids=len(view.cited_ids),
            unresolved_citations=len(view.unresolved_citations),
        )
        meta.update(units=judged, exams=list(exams.values()), used_evidence_refs=used,
                    unresolved_citation_ids=view.unresolved_citations,
                    sources=[{k: v for k, v in item.items() if k not in ("text", "arguments")}
                             for item in view.evidence])
        if metrics["scored_facts"]:
            u, c = metrics["unsupported_facts"], metrics["contradicted_facts"]
            verdict = "contradicted" if c else "unsupported" if u else "supported"
            cascade = "unverified_citations" if view.unresolved_citations else "pass"
            meta.update(verdict=verdict, native_verdict=verdict, error_profile=error_profile(u, c),
                        cascade_outcome="hallucination" if u + c else cascade,
                        reason=" ".join(f"[u{x['id']}] {x['reason']}" for x in judged))
        elif judged:
            meta["skip_reason"] = "image_only" if metrics["image_only_facts"] else "no_facts"
        return EvaluationResult(
            episode_id=trace.episode_id, observation_id=obs, turn_index=turn,
            dimension="grounding", evaluator=EVALUATOR_NAME, score=metrics["fact_precision"],
            metrics=metrics, metadata=meta,
        )

    def summarize(self, group: list[EvaluationResult]) -> dict:
        if self.config.protocol == targets.PROTOCOL:
            return targets.summarize_targets(group)
        return {**summarize_grounding(group), "protocol": PROTOCOL, "judge_prompt": self.config.judge_prompt}
