"""One rubric and a packaged prompt for each grading task."""
from __future__ import annotations

import hashlib
from importlib.resources import files
import json
import re
from typing import Any, get_args

import yaml

from .schemas import DimensionConfig, PromptKey

RUBRIC_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
GROUNDING_SCORES = {"supported": 1.0, "unsupported": 0.0, "contradicted": 0.0}
PROMPT_SCORES: dict[PromptKey, dict[str, float]] = {
    "diagnosis": RUBRIC_SCORES,
    "grounding": GROUNDING_SCORES,
}
JUDGE_MODEL_FIELDS = ("model", "temperature", "max_tokens", "top_p", "top_k", "min_p",
                      "presence_penalty", "repetition_penalty")


def grading_prompt(key: PromptKey) -> str:
    """Load prompts only when an assessment actually uses a judge."""
    source = files(__package__).joinpath("grading_prompts.yaml")
    try:
        prompts = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ValueError("cannot load grading_prompts.yaml") from exc
    if (not isinstance(prompts, dict) or set(prompts) != set(get_args(PromptKey))
            or any(not isinstance(value, str) or not value.strip() for value in prompts.values())):
        raise ValueError("grading_prompts.yaml requires nonempty diagnosis, grounding and confidence prompts")
    if key not in prompts:
        raise ValueError("unknown grading prompt")
    return prompts[key]


def score_verdict(verdict: str, policy: dict[str, float]) -> float:
    """Map a saved verdict to a score without querying a model."""
    value = policy.get(verdict) if isinstance(verdict, str) else None
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("missing or invalid score mapping")
    return float(value)


_THOUGHT_RE = re.compile(r"<unused94>thought\b.*?<unused95>|<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _parse(raw: str, policy: dict[str, float] = RUBRIC_SCORES) -> dict[str, Any]:
    """Accept plain or fenced JSON. The rubric determines the score."""
    text = _THOUGHT_RE.sub("", raw).strip()
    if re.search(r"<(?:/?think|unused9[45])>", text, re.IGNORECASE):
        raise ValueError("incomplete judge reasoning block")
    start, end = text.find("{"), text.rfind("}")
    if not 0 <= start < end:
        raise ValueError("missing judge JSON")
    payload = json.loads(text[start:end + 1])
    verdict = payload.get("verdict")
    reason = payload.get("reason", payload.get("reasoning", ""))
    if not isinstance(reason, str):
        raise ValueError("judge reason must be a string")
    score = score_verdict(verdict, policy)
    if "score" in payload and (type(payload["score"]) not in (int, float) or payload["score"] != score):
        raise ValueError("conflicting verdict and score")
    return {"verdict": verdict, "native_verdict": verdict, "reason": reason, "score": score}


class LLMJudge:
    """Use the same grading instructions and score mapping across models."""

    def __init__(self, model: Any, *, prompt_key: PromptKey = "diagnosis", max_retries: int = 1):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")
        self.model = model
        self.max_retries = max_retries
        self.prompt_key = prompt_key
        self.system_prompt = grading_prompt(prompt_key)
        self.scoring_policy = dict(PROMPT_SCORES.get(prompt_key, RUBRIC_SCORES))

    @classmethod
    def from_config(cls, config: DimensionConfig, model_config, timeout: float, *, model=None):
        from ..model import Model

        if not config.judge_model:
            raise ValueError("missing judge_model")
        if model is None:
            model = Model.from_config(config.judge_model, model_config, timeout=timeout)
        return cls(model, prompt_key=config.prompt_key)

    def snapshot(self) -> dict:
        config = getattr(self.model, "config", {})
        identity = {key: config[key] for key in JUDGE_MODEL_FIELDS if key in config}
        identity.update(prompt="rubric", prompt_key=self.prompt_key,
                        grading_prompt=self.system_prompt,
                        prompt_sha256=hashlib.sha256(self.system_prompt.encode()).hexdigest(),
                        scoring_policy=dict(self.scoring_policy), max_retries=self.max_retries)
        template = config.get("chat_template_kwargs") or {}
        if "enable_thinking" in template:
            identity["enable_thinking"] = template["enable_thinking"]
        return identity

    def payload_messages(self, payload: dict[str, Any]) -> list[dict]:
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def messages(self, candidate: str, reference: str, *, question: str | None = None) -> list[dict]:
        return self.payload_messages(
            {"question": question, "reference_answer": reference, "candidate_answer": candidate}
        )

    def judge(self, candidate: str, reference: str, *, question: str | None = None) -> dict[str, Any]:
        messages = self.messages(candidate, reference, question=question)
        complete = getattr(self.model, "complete", self.model)
        for attempt in range(self.max_retries + 1):
            response = complete(messages)
            raw = response.get("content") if isinstance(response, dict) else response
            try:
                if not isinstance(raw, str):
                    raise ValueError("invalid judge response")
                grade = _parse(raw, self.scoring_policy)
                grade["request_sha256"] = hashlib.sha256(json.dumps(
                    messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                return grade
            except ValueError:
                if attempt == self.max_retries:
                    raise
        raise AssertionError("unreachable")
