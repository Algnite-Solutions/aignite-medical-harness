"""Versioned, transparent CXR assertion overlap; never a clinical accuracy judge.

An assertion is (concept, present/absent/uncertain). Unmentioned concepts are
unknown, not true negatives. Rules have bounded clause scope; they do not resolve
anatomy, severity, temporal comparison or every English negation construction.
The pinned upstream implementation and v1 results remain unchanged.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

from ._vendor.automedbench_report.report_scorer import OBSERVATION_SCHEMA, rouge_l_f1
from .cxr_report import LIMITS, PRIMARY_METRIC, _case_mean, _case_turn, _mean, report_rows
from .data import Dataset
from .evaluation import BaseScorer, EpisodeEvaluation, ScorerReport
from .evaluation.base import Decisions

SCORER = "mimic_cxr_assertion_v2"
CONCEPTS = {label: tuple(rule["positive"]) for label, rule in OBSERVATION_SCHEMA.items()}
CONCEPTS.update({
    "consolidation": (r"\bconsolidation\b", r"\binfiltrate[s]?\b", r"\bpneumonia\b"),
    "cardiomegaly": (*CONCEPTS["cardiomegaly"],
                     r"\benlarged (?:cardiac|cardiomediastinal) silhouette\b"),
    # A mention of a paratracheal region or an ordinary lymph node is insufficient.
    "adenopathy_or_mass": (r"\b(?:lymphadenopathy|adenopathy|mass(?:es)?)\b",),
    "atelectasis": (r"\batelecta(?:sis|tic)\b",),
})
PATTERNS = {label: re.compile("|".join(f"(?:{p})" for p in patterns))
            for label, patterns in CONCEPTS.items()}
CLAUSES = re.compile(r"[.;:\n]|\b(?:but|however|although|yet)\b|"
                     r"(?:,|\band\b)\s*(?=(?:a|an|there|mild|small|moderate|large)\b)")
NEGATED = re.compile(r"\b(?:no|not|without|neither|absence of|negative for|free of)\b")
UNCERTAIN = re.compile(r"\b(?:cannot exclude|can not exclude|not exclude[ds]?|"
                       r"possible|possibly|probable|probably|likely|may|might|"
                       r"could|suggestive of|suspicious for|questionable)\b")
NEGATED_AFTER = re.compile(r"^\s*(?:(?:is|are|was|were)\s+)?"
                           r"(?:absent|not (?:seen|identified|present|visualized))\b")
UNCERTAIN_AFTER = re.compile(r"^\s*(?:(?:is|are)\s+)?(?:not excluded|cannot be excluded)\b")
NORMAL_HEART = re.compile(r"\b(?:heart(?: size)? (?:is )?normal(?: in size)?|"
                          r"(?:cardiac|cardiomediastinal) silhouette (?:is )?normal)\b")
PUNCTUATION = str.maketrans({"–": "-", "—": "-", "−": "-", "‘": "'", "’": "'",
                            "“": '"', "”": '"', "…": "...", "\u00a0": " "})


class CXRAssertionScorer(BaseScorer):
    """Average 70% assertion F1 and 30% ROUGE-L across all expected cases."""

    name = SCORER
    primary_metric = PRIMARY_METRIC

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        """Normalize Unicode for metrics only. Invalid reports score zero."""
        per_episode = {ep.id: EpisodeEvaluation() for ep in dataset.episodes}
        cases = []
        for eid, row, reference, text in report_rows(dataset, decisions):
            errors = report_errors(text)
            pair = assertion_metrics(reference, text or "")
            rouge = rouge_l_f1(normalize(reference), normalize(text or "")) if not errors else 0.0
            turn = _case_turn(row, not errors, "assertion_f1", pair["f1"], rouge,
                              report_format_errors=errors, diagnostics=pair)
            per_episode[eid].turns.append(turn)
            cases.append(turn)

        rate = _case_mean(cases)
        valid = [c for c in cases if c.valid_answer]
        report = self._report(per_episode, {
            "cases_total": len(cases), "valid_reports": len(valid),
            "mean_assertion_f1": _mean([c.metrics["assertion_f1"] for c in cases]),
            "mean_rouge_l_f1": _mean([c.metrics["rouge_l_f1"] for c in cases]),
            "valid_case_mean_score": _mean([c.primary_score for c in valid]),
            "reference_covered_cases": sum(c.metadata["diagnostics"]["reference_covered"] for c in cases),
            "valid_prediction_covered_cases": sum(c.metadata["diagnostics"]["prediction_covered"] for c in valid),
            "valid_double_empty_cases": sum(c.metadata["diagnostics"]["double_empty"] for c in valid),
        }, primary_rate=rate)
        report.protocol = {
            "version": 2, "concepts": list(CONCEPTS),
            "assertion_states": ["present", "absent", "uncertain"],
            "unmentioned": "unknown; no true-negative or empty-set credit",
            "weights": {"assertion_f1": 0.7, "rouge_l_f1": 0.3},
            "invalid_policy": "zero per case; all expected turns retained",
            "text_policy": "raw length/letters/printability; NFKC and punctuation normalization for metrics",
            "strict_ama": "reported separately; never gates content score",
            "official_leaderboard_result": False,
            "limitations": "rule overlap, not clinical correctness; no anatomy, severity or temporal reasoning",
        }
        return report


def normalize(text: str) -> str:
    """Normalize only a scoring copy; saved predictions are never rewritten."""
    return unicodedata.normalize("NFKC", text).translate(PUNCTUATION).lower()


def extract_assertions(text: str) -> set[tuple[str, str]]:
    assertions = set()
    for clause in CLAUSES.split(normalize(text)):
        # Pseudo-negation describes stability, not absence of the finding.
        clause = re.sub(r"\bno (?:significant |interval )?change(?: in)?\b|\bnot only\b",
                        "stable", clause)
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(clause):
                # Limit scope to eight preceding words in the current clause.
                before = " ".join(re.findall(r"[a-z]+", clause[:match.start()])[-8:])
                after = clause[match.end():]
                if UNCERTAIN.search(before) or UNCERTAIN_AFTER.search(after):
                    state = "uncertain"
                elif NEGATED.search(before) or NEGATED_AFTER.search(after):
                    state = "absent"
                else:
                    state = "present"
                assertions.add((label, state))
        if NORMAL_HEART.search(clause):
            assertions.add(("cardiomegaly", "absent"))
    return assertions


def assertion_metrics(reference: str, prediction: str) -> dict:
    gold, pred = extract_assertions(reference), extract_assertions(prediction)
    tp, fp, fn = len(gold & pred), len(pred - gold), len(gold - pred)
    return {"tp": tp, "fp": fp, "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else 0.0,
            "reference_assertions": sorted(gold), "predicted_assertions": sorted(pred),
            "reference_covered": bool(gold), "prediction_covered": bool(pred),
            "double_empty": not gold and not pred}


def report_errors(text: str | None) -> list[str]:
    if text is None:
        return ["missing_findings"]
    errors = []
    if not LIMITS["min_chars"] <= len(text) <= LIMITS["max_chars"]:
        errors.append("length_out_of_range")
    if sum(c.isalpha() for c in text) < LIMITS["min_alpha_chars"]:
        errors.append("too_few_letters")
    if any(not c.isprintable() and c not in "\n\r\t" for c in text):
        errors.append("nonprintable_characters")
    return errors
