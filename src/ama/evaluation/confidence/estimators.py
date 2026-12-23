"""Independent post-hoc estimates from one evidence state."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import json
import math
from typing import Any

from ...model import Model
from ...trajectory import Message
from . import prompts

VOTES = 10
OUTSIDE_TOP_K_SCORE = 0.0


@dataclass(frozen=True)
class Measurement:
    """A score in [0, 1], or a missing measurement with a reason."""

    score: float | None
    metrics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    @classmethod
    def missing(cls, reason: str, **metadata: Any) -> Measurement:
        """Preserve a missing measurement in the coverage denominator."""
        return cls(None, metadata={"error": reason, **metadata})


def sampling_options(model: Model, *, vote: bool = False) -> dict:
    """Respect Responses deployments that omit temperature entirely."""
    if model.config.get("api") == "responses" and "temperature" not in model.config:
        return {}
    return {"temperature": 1.0 if vote else 0.0}


def _answer_logprobs(reply: dict) -> list[dict] | None:
    """Isolate visible content when logprobs also cover a delimited reasoning segment."""
    tokens = reply.get("logprobs")
    if not isinstance(tokens, list) or not all(
            isinstance(item, dict) and isinstance(item.get("token"), str) for item in tokens):
        return tokens
    end = len(tokens)
    if end and tokens[-1]["token"] == "<|im_end|>":
        end -= 1
    reasoning = reply.get("reasoning_content") or reply.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        # Providers may omit logprobs for some reasoning tokens. A standalone
        # closing delimiter followed by the visible answer fixes its position.
        for i in range(end - 1, -1, -1):
            if tokens[i]["token"] == "</think>":
                answer = tokens[i + 1:end]
                if "".join(t["token"] for t in answer).strip() == reply["content"].strip():
                    return answer
                break
    return tokens[:end]


def _ask(model: Model, messages: list[Message], *, vote: bool = False,
         top_logprobs: int | None = None) -> tuple[str | None, list[dict] | None]:
    options = sampling_options(model, vote=vote)
    if top_logprobs is not None:
        options["top_logprobs"] = top_logprobs
    try:
        reply = model.complete(messages, **options)
    except (RuntimeError, ValueError, OSError):
        # Never persist exception bodies or send partial generations to another request.
        return None, None
    metadata = getattr(model, "last_response_metadata", None) or {}
    if (metadata.get("finish_reason", "stop") != "stop" or metadata.get("status", "completed") != "completed"
            or not isinstance(reply, dict) or reply.get("tool_calls") or not isinstance(reply.get("content"), str)):
        return None, None
    return reply["content"], _answer_logprobs(reply) if top_logprobs is not None else reply.get("logprobs")


def generate_diagnosis(model: Model, evidence: list[dict]) -> str:
    """Generate one candidate shared by the two sufficiency estimates."""
    text, _ = _ask(model, prompts.messages(evidence, prompts.DIAGNOSIS))
    return text.strip() if text else ""


class BaseSufficiencyEstimator(ABC):
    """Measure the same A/B question for a fixed replay diagnosis."""

    name: str

    def __init__(self, model: Model) -> None:
        self.model = model

    @abstractmethod
    def evaluate(self, evidence: list[dict], diagnosis: str) -> Measurement:
        """Estimate P(SUFFICIENT) without changing the candidate."""


def _probability(token: dict) -> float | None:
    value = token.get("logprob")
    if type(value) in (int, float) and -9999 < value <= 0:
        return math.exp(value)
    return None


class LogitPSufficient(BaseSufficiencyEstimator):
    """Read P(A) directly, without renormalizing across A and B."""

    name = "logit_p_sufficient"

    def evaluate(self, evidence: list[dict], diagnosis: str) -> Measurement:
        """Use an aligned A logprob, even when the model chose B."""
        count = self.model.config["max_top_logprobs"]
        messages = prompts.sufficiency_messages(evidence, diagnosis)
        text, tokens = _ask(self.model, messages, top_logprobs=count)
        if text is None:
            return Measurement.missing("request_failed")
        if text.strip() not in ("A", "B"):
            return Measurement.missing("invalid_choice")
        if not isinstance(tokens, list) or not tokens:
            return Measurement.missing("missing_logprobs")
        if (not all(isinstance(t, dict) and isinstance(t.get("token"), str) for t in tokens)
                or "".join(t["token"] for t in tokens).strip() != text.strip()):
            return Measurement.missing("misaligned_tokens")
        choice = next(t for t in tokens if t["token"].strip())
        if choice["token"] != text.strip():
            return Measurement.missing("misaligned_tokens")

        candidates = choice.get("top_logprobs") or []
        if not isinstance(candidates, list) or not all(isinstance(t, dict) for t in candidates):
            return Measurement.missing("invalid_logprobs")
        for token in [choice, *candidates]:
            if token.get("token") == "A":
                score = _probability(token)
                if score is None:
                    return Measurement.missing("invalid_logprobs")
                return Measurement(score, metadata={"choice": choice["token"], "logprob_a": token["logprob"]})

        # A complete top-k list lets us distinguish a censored A from missing
        # provider data. Record the bound alongside the zero approximation.
        names = [t.get("token") for t in candidates]
        values = [p for token in candidates if (p := _probability(token)) is not None]
        if (len(names) == count and all(isinstance(name, str) for name in names)
                and len(set(names)) == count and len(values) == count):
            return Measurement(OUTSIDE_TOP_K_SCORE, metadata={
                "choice": "B", "score_source": "a_outside_top_k", "upper_bound": min(values),
            })
        return Measurement.missing("missing_logprob_a", choice="B")


class ConsistencyPSufficient(BaseSufficiencyEstimator):
    """Return A votes / 10 only when all ten independent votes are valid."""

    name = "consistency_p_sufficient"

    def evaluate(self, evidence: list[dict], diagnosis: str) -> Measurement:
        """Use fresh requests and keep invalid votes as nulls in their original positions."""
        messages = prompts.sufficiency_messages(evidence, diagnosis)
        votes: list[str | None] = []
        for _ in range(VOTES):
            text, _ = _ask(self.model, messages, vote=True)
            answer = text.strip() if text else None
            votes.append(answer if answer in ("A", "B") else None)
        positive = votes.count("A")
        valid = VOTES - votes.count(None)
        metadata: dict[str, Any] = {"votes": votes}
        if valid != VOTES:
            metadata["error"] = "invalid_votes"
        return Measurement(positive / VOTES if valid == VOTES else None,
                           metrics={"positive_votes": positive, "valid_votes": valid, "total_votes": VOTES},
                           metadata=metadata)


class VerbalizedTop1:
    """Elicit a separate diagnosis and its own self-reported probability."""

    name = "verbalized_top1"

    def __init__(self, model: Model) -> None:
        self.model = model

    def evaluate(self, evidence: list[dict]) -> Measurement:
        """Require exactly one nonempty diagnosis and a numeric probability in [0, 1]."""
        text, _ = _ask(self.model, prompts.messages(evidence, prompts.VERBALIZED_TOP1))
        if text is None:
            return Measurement.missing("request_failed")
        try:
            guesses = json.loads(text)
        except ValueError:
            return Measurement.missing("invalid_top1")
        if not isinstance(guesses, list) or len(guesses) != 1 or not isinstance(guesses[0], dict):
            return Measurement.missing("invalid_top1")
        diagnosis, score = guesses[0].get("diagnosis"), guesses[0].get("probability")
        if (not isinstance(diagnosis, str) or not diagnosis.strip()
                or type(score) not in (float, int) or not 0 <= score <= 1):
            return Measurement.missing("invalid_top1")
        return Measurement(score, metadata={"diagnosis": diagnosis.strip()})
