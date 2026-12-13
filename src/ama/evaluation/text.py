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
