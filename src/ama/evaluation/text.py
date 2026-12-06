"""Text normalization helpers shared by evaluation metrics."""
from __future__ import annotations

import re
import unicodedata


def normalize_answer(value: object) -> str:
    """Case-fold and strip punctuation for standard VQA answer comparison."""
    if not isinstance(value, str):
        return ""
    folded = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", folded).split())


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
