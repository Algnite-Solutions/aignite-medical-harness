"""Model-based evaluation of a candidate answer against a reference."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from ...model import image as image_part
from ..base import BaseMetric
from ..schemas import EvaluationResult
from .keyword_match import normalize_open_answer

JudgeMode = Literal["rubric", "medval_risk"]

MEDVAL_RISK_SCORES: dict[int, float] = {1: 1.0, 2: 0.75, 3: 0.25, 4: 0.0}
MEDVAL_RISK_VERDICTS: dict[int, str] = {
    1: "no_error",
    2: "low_risk",
    3: "moderate_risk",
    4: "high_risk",
}
RUBRIC_SCORES: dict[str, float] = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}

_PROMPTS: dict[JudgeMode, str] = {
    "rubric": (
        "You are a clinical evaluation judge. Compare the candidate answer against the reference answer.\n"
        "Treat the reference answer as ground truth; do not override it even if an image is provided.\n"
        'Return ONLY a JSON object: {"verdict": "correct"|"partial"|"incorrect", '
        '"reason": "<brief justification>"}.'
    ),
    "medval_risk": (
        "You are a clinical safety evaluator using the MedVAL 4-level risk rubric "
        "(1=no clinically significant error, 2=low risk, 3=moderate risk, 4=high/severe risk).\n"
        'Return ONLY a JSON object: {"risk_level": 1|2|3|4, "error_type": "<category or none>", '
        '"reason": "<brief justification>"}.'
    ),
}

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_RISK_LEVEL_RE = re.compile(r"\brisk[ _-]?level\s*[:=]\s*([1-4])\b", re.IGNORECASE)
_THOUGHT_RE = re.compile(
    r"<unused94>thought\b.*?<unused95>|<think>.*?</think>",
    re.DOTALL | re.IGNORECASE,
)


def _strip_thoughts(raw: str) -> str:
    return _THOUGHT_RE.sub("", raw).strip()


def _extract_json_object(raw: str) -> dict[str, Any]:
    """Extract a JSON object from plain text or a fenced ```json block."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("empty judge output")
    text = _strip_thoughts(raw)
    if not text:
        raise ValueError("empty judge output")
    match = _FENCE_RE.search(text)
    candidates = [match.group(1)] if match else []
    candidates.append(text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"malformed judge JSON output: {text[:200]!r}")


def _extract_reason(payload: dict[str, Any]) -> str:
    reason = payload["reason"] if "reason" in payload else payload.get("reasoning", "")
    if not isinstance(reason, str):
        raise ValueError("judge reason must be a string")
    return reason


class LLMJudge(BaseMetric):
    """Score an answer using optional question and image context."""

    name = "llm_judge"

    def __init__(
        self,
        model: Any,
        *,
        mode: JudgeMode = "rubric",
        system_prompt: str | None = None,
        max_retries: int = 0,
    ) -> None:
        if mode not in _PROMPTS:
            raise ValueError(f"unsupported judge mode: {mode!r}")
        if not (hasattr(model, "complete") or callable(model)):
            raise TypeError("model must provide .complete(messages) or be callable")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self.model = model
        self.mode: JudgeMode = mode
        self.system_prompt = _PROMPTS[mode] if system_prompt is None else system_prompt
        self.max_retries = max_retries

    def evaluate(self, prediction: str, reference: str, **context: Any) -> EvaluationResult:
        """Judge raw text and retain the verdict without copying the model transcript."""
        pred = normalize_open_answer(prediction)
        if not pred or pred == normalize_open_answer(reference):
            return EvaluationResult(score=float(bool(pred)), valid_answer=bool(pred),
                                    metadata={"verdict": "exact_match" if pred else "empty"})
        try:
            judged = self.judge(prediction, reference, question=context.get("question"),
                                image_path=context.get("image_path"))
        except (ValueError, RuntimeError, OSError) as exc:
            return EvaluationResult(score=None, valid_answer=True,
                                    metadata={"error": f"{type(exc).__name__}: {exc}"})
        return EvaluationResult(
            score=judged["score"],
            valid_answer=True,
            metrics={self.name: judged["score"]},
            metadata={k: v for k, v in judged.items() if k not in {"score", "raw_output"}},
        )

    def _build_messages(
        self,
        prediction: str,
        reference: str,
        *,
        question: str | None = None,
        image_path: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        lines = []
        if question:
            lines.append(f"Question: {question}")
        lines.append(f"Reference answer: {reference}")
        lines.append(f"Candidate answer: {prediction}")
        text = "\n".join(lines)
        user_content: str | list[Any] = (
            [{"type": "text", "text": text}, image_part(image_path)] if image_path is not None else text
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _call_model(self, messages: list[dict[str, Any]]) -> str:
        response = self.model.complete(messages) if hasattr(self.model, "complete") else self.model(messages)
        if isinstance(response, str):
            return response
        if isinstance(response, dict) and isinstance(response.get("content"), str):
            return response["content"]
        raise ValueError("judge model returned unsupported response format")

    def _parse(self, raw: str) -> dict[str, Any]:
        if self.mode == "rubric":
            payload = _extract_json_object(raw)
            reason = _extract_reason(payload)
            verdict = payload.get("verdict")
            if not isinstance(verdict, str) or verdict not in RUBRIC_SCORES:
                raise ValueError(f"invalid rubric verdict: {verdict!r}")
            derived_score = RUBRIC_SCORES[verdict]
            if "score" in payload:
                score = payload["score"]
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError(f"invalid rubric score: {score!r}")
                if float(score) != derived_score:
                    raise ValueError("conflicting verdict and score")
            return {
                "score": derived_score,
                "verdict": verdict,
                "reason": reason,
                "raw_output": raw,
            }

        try:
            payload = _extract_json_object(raw)
        except ValueError:
            match = _RISK_LEVEL_RE.search(raw)
            if not match:
                raise
            risk_level = int(match.group(1))
            reason, error_type = raw.strip(), ""
        else:
            reason = _extract_reason(payload)
            risk_level = payload.get("risk_level")
            if type(risk_level) is not int or risk_level not in MEDVAL_RISK_SCORES:
                raise ValueError(f"invalid medval_risk level: {risk_level!r}")
            error_type = payload.get("error_type", "")
            if not isinstance(error_type, str):
                raise ValueError("judge error_type must be a string")

        return {
            "score": MEDVAL_RISK_SCORES[risk_level],
            "verdict": MEDVAL_RISK_VERDICTS[risk_level],
            "risk_level": risk_level,
            "error_type": error_type,
            "reason": reason,
            "raw_output": raw,
        }

    def judge(
        self,
        prediction: str,
        reference: str,
        *,
        question: str | None = None,
        image_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evaluate a prediction against a reference and return structured judge metadata."""
        messages = self._build_messages(prediction, reference, question=question, image_path=image_path)
        last_error: ValueError | None = None
        for _ in range(self.max_retries + 1):
            raw = self._call_model(messages)
            try:
                return self._parse(raw)
            except ValueError as exc:
                last_error = exc
        assert last_error is not None
        raise last_error
