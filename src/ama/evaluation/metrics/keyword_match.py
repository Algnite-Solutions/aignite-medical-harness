"""Conservative phrase matching with an optional vocabulary of equivalent terms."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

from ..base import BaseMetric
from ..schemas import EvaluationResult


def normalize_open_answer(value: object) -> str:
    """Normalize open-ended clinical text while preserving signs, ranges, and comparators."""
    if not isinstance(value, str):
        return ""
    folded = unicodedata.normalize("NFKC", value).casefold().replace("−", "-")
    folded = folded.replace("<=", "≤").replace(">=", "≥").replace("!=", "≠")
    folded = re.sub(r"(?<=[^\W\d_])-(?=[^\W\d_])", " ", folded)
    # Join ranges first so the separator stays distinct from a unary sign.
    folded = re.sub(r"(?<=\d)\s*[-–]\s*(?=[+-]?\d)", "-", folded)
    folded = re.sub(r"(?<=\w)\s+([+±-])(?![\w+±-]|\s*\d)", r"\1", folded)
    folded = re.sub(r"(?<!\w)([+±-])\s+(?=\d)", r"\1", folded)
    folded = re.sub(r"([<>=≤≥≠])\s+(?=[+±-]?\d)", r"\1", folded)
    folded = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", folded)
    return " ".join(re.sub(r"[^\w\s.+<>=≤≥≠±-]", " ", folded).split())


_NEGATED_BEFORE = re.compile(
    r"\b(?:no|not|without|denies|denied|negative for|unlikely|exclude[ds]?|history of|"
    r"rule[ds]? out|absence of)\b(?:\s+\w+){0,3}\s*$"
)
_NEGATED_AFTER = re.compile(r"^\s+(?:(?:is|was|has been) )?(?:ruled out|unlikely|excluded|absent)\b")


class KeywordMatch(BaseMetric):
    """Match one unambiguous concept. Without a vocabulary, use the reference phrase."""

    name = "keyword_match"

    def __init__(self, synonyms: Mapping[str, Sequence[str]] | None = None):
        self.patterns = {normalize_open_answer(label): self._pattern((label, *aliases))
                         for label, aliases in (synonyms or {}).items()}

    @staticmethod
    def _pattern(terms: Sequence[str]) -> re.Pattern[str]:
        phrases = "|".join(re.escape(normalize_open_answer(term)) for term in terms)
        return re.compile(r"(?<!\S)(?:" + phrases + r")(?!\S)")

    def evaluate(self, prediction: str, reference: str, **context: Any) -> EvaluationResult:
        text, gold = normalize_open_answer(prediction), normalize_open_answer(reference)
        if not gold or (self.patterns and gold not in self.patterns):
            raise ValueError("missing or unknown keyword reference")
        patterns = self.patterns or {gold: self._pattern((gold,))}
        matches = set()
        negated = False
        for label, pattern in patterns.items():
            for hit in pattern.finditer(text):
                matches.add(label)
                if _NEGATED_BEFORE.search(text[:hit.start()]) or _NEGATED_AFTER.match(text[hit.end():]):
                    negated = True
        ambiguous = negated or len(matches) > 1
        label = next(iter(matches)) if matches and not ambiguous else None
        status = "ambiguous" if ambiguous else "matched" if label else "unmapped" if text else "missing"
        return EvaluationResult(score=float(label == gold), valid_answer=bool(text),
                                metadata={"matched_label": label, "status": status})
