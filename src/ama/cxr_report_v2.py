"""Versioned, transparent CXR assertion overlap; never a clinical accuracy judge.

An assertion is (concept, present/absent/uncertain). Unmentioned concepts are
unknown, not true negatives. Rules have bounded clause scope; they do not resolve
anatomy, severity, temporal comparison or every English negation construction.
The pinned upstream implementation and v1 results remain unchanged.
"""
from __future__ import annotations

import re
import unicodedata

from ._vendor.automedbench_report.report_scorer import OBSERVATION_SCHEMA, rouge_l_f1
from .cxr_report import LIMITS, _mean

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


def report_rows(dataset, decisions):
    """Read only saved Decisions and evaluator targets, never raw model messages."""
    from .scorer import expected_rows

    for episode in dataset.episodes:
        target = dataset.targets.get(episode.id)
        for row in expected_rows(episode, decisions):
            answer = target.turns.get(row["turn_id"], {}).get("answer") if target else None
            reference = answer.get("findings") if isinstance(answer, dict) else None
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"missing reference findings: {episode.id}/{row['turn_id']}")
            decision = row.get("decision")
            answer = decision.get("answer") if isinstance(decision, dict) else None
            text = answer.get("findings") if isinstance(answer, dict) else None
            text = text if isinstance(text, str) and row["termination"] == "completed" else None
            yield episode.id, row, reference, text


def score_mimic_cxr_report_v2(dataset, decisions: dict, *, histories=None) -> dict:
    per_episode, cases = {}, []
    for episode_id, row, reference, text in report_rows(dataset, decisions):
        errors = report_errors(text)
        pair = assertion_metrics(reference, text or "")
        f1 = pair["f1"] if not errors else 0.0
        rouge = rouge_l_f1(normalize(reference), normalize(text or "")) if not errors else 0.0
        entry = {"turn_id": row["turn_id"], "termination": row["termination"],
                 "report_format_valid": not errors, "report_format_errors": errors,
                 "assertion_f1": f1, "rouge_l_f1": rouge,
                 "case_score": round(0.7 * f1 + 0.3 * rouge, 4),
                 "diagnostics": pair}
        per_episode.setdefault(episode_id, {"turns": []})["turns"].append(entry)
        cases.append(entry)
    if not cases:
        raise ValueError("no expected turns to score")
    valid = [c for c in cases if c["report_format_valid"]]
    aggregate = {"cases_total": len(cases), "valid_reports": len(valid),
                 "case_mean_score": _mean([c["case_score"] for c in cases]),
                 "mean_assertion_f1": _mean([c["assertion_f1"] for c in cases]),
                 "mean_rouge_l_f1": _mean([c["rouge_l_f1"] for c in cases]),
                 "valid_case_mean_score": _mean([c["case_score"] for c in valid]),
                 "reference_covered_cases": sum(c["diagnostics"]["reference_covered"] for c in cases),
                 "valid_prediction_covered_cases": sum(c["diagnostics"]["prediction_covered"] for c in valid),
                 "valid_double_empty_cases": sum(c["diagnostics"]["double_empty"] for c in valid)}
    return {"scorer": SCORER, "per_episode": per_episode, "aggregate": aggregate,
            "protocol": {"version": 2, "concepts": list(CONCEPTS),
                         "assertion_states": ["present", "absent", "uncertain"],
                         "unmentioned": "unknown; no true-negative or empty-set credit",
                         "weights": {"assertion_f1": 0.7, "rouge_l_f1": 0.3},
                         "invalid_policy": "zero per case; all expected turns retained",
                         "text_policy": "raw length/letters/printability; NFKC and punctuation normalization for metrics",
                         "strict_ama": "reported separately; never gates content score",
                         "official_leaderboard_result": False,
                         "limitations": "rule overlap, not clinical correctness; no anatomy, severity or temporal reasoning"}}
