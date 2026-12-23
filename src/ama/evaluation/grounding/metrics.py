"""Derive all denominators from the same validated fact records."""
from __future__ import annotations

from collections import Counter, defaultdict

from ..base import rate
from ..schemas import EvaluationResult
from .judgments import CLAIM_TYPES, VERDICTS

ERROR_PROFILES = ("all_supported", "only_unsupported", "only_contradicted", "both_u_and_c")
CASCADE_OUTCOMES = ("pass", "hallucination", "unverified_citations")


def _claim_metrics(units: list[dict]) -> dict:
    """Pool atomic judgments by type, excluding unreviewed images from both denominators."""
    counts = Counter((f["claim_type"], f["verdict"]) for u in units for f in u["facts"])
    result = {"duplicate_answers": sum(u.get("answer_status") == "duplicate" for u in units)}
    for kind in CLAIM_TYPES:
        labels = {v: counts[kind, v] for v in (*VERDICTS, "image_only")}
        result[kind + "_counts"] = labels
        result[kind + "_support_rate"] = rate(labels["supported"], sum(labels[v] for v in VERDICTS))
    return result


def decision_metrics(units: list[dict], word_count: int) -> dict:
    facts = [f for u in units for f in u["facts"]]
    labels = Counter(f["verdict"] for f in facts)
    sentences = Counter(u["verdict"] for u in units)
    n = sum(labels[v] for v in VERDICTS)
    supported = labels["supported"]
    scored = sum(sentences[v] for v in VERDICTS)
    typed = _claim_metrics(units)
    for kind in CLAIM_TYPES:
        field = kind + "_support_rate"
        typed[field] = typed[field]["value"]
    return {
        **typed,
        "total_units": len(units), "substantive_units": scored,
        "supported_units": sentences["supported"], "unsupported_units": sentences["unsupported"],
        "contradicted_units": sentences["contradicted"], "hallucinated_units": scored - sentences["supported"],
        "scored_facts": n, "supported_facts": supported, "unsupported_facts": labels["unsupported"],
        "contradicted_facts": labels["contradicted"], "image_only_facts": labels["image_only"],
        "missing_evidence_refs": sum(f["missing_evidence_ref"] for f in facts),
        "fact_precision": supported / n if n else None,
        "hallucination_rate": (n - supported) / n if n else None,
        "sentence_pass_rate": sentences["supported"] / scored if scored else None,
        "fact_density": sentences["supported"] / len(units) if units else None,
        "word_count": word_count,
        "grounded_facts_per_100_words": round(100 * supported / word_count, 2) if word_count else None,
    }


def trajectory_score(decisions: list[EvaluationResult]) -> float | None:
    """A failed decision invalidates the episode. Legitimate skips add no facts."""
    if any(row.incomplete for row in decisions):
        return None
    n = sum(row.metrics["scored_facts"] for row in decisions)
    if not n:
        return None
    return sum(row.metrics["supported_facts"] for row in decisions) / n


def _trajectory_metrics(rows: list[EvaluationResult]) -> dict:
    # A saved episode can contain several submitted decisions. Never give long
    # episodes extra weight or let a failed decision turn into an automatic pass.
    episodes = defaultdict(list)
    for row in rows:
        episodes[row.metadata["run_id"], row.episode_id].append(row)
    scores, verdicts, profiles, cascades = [], Counter(), Counter(), Counter()
    for decisions in episodes.values():
        score = trajectory_score(decisions)
        if score is None:
            continue
        u = sum(d.metrics["unsupported_facts"] for d in decisions)
        c = sum(d.metrics["contradicted_facts"] for d in decisions)
        scores.append(score)
        verdicts["contradicted" if c else "unsupported" if u else "supported"] += 1
        profiles[error_profile(u, c)] += 1
        unresolved = any(d.metrics["unresolved_citations"] for d in decisions)
        cascades["hallucination" if u + c else "unverified_citations" if unresolved else "pass"] += 1
    return {
        "expected": len(episodes), "coverage": rate(len(scores), len(episodes)),
        "score": rate(sum(scores), len(scores)),
        "trajectory_pass_rate": rate(verdicts["supported"], len(scores)),
        "trajectory_mistake_rate": rate(len(scores) - verdicts["supported"], len(scores)),
        "verdict_counts": {v: verdicts[v] for v in VERDICTS},
        "error_profile_counts": {p: profiles[p] for p in ERROR_PROFILES},
        "cascade_counts": {c: cascades[c] for c in CASCADE_OUTCOMES},
    }


def error_profile(unsupported: int, contradicted: int) -> str:
    if unsupported:
        return "both_u_and_c" if contradicted else "only_unsupported"
    return "only_contradicted" if contradicted else "all_supported"


def summarize_grounding(rows: list[EvaluationResult]) -> dict:
    def total(field: str) -> int:
        return sum(r.metrics[field] for r in rows)

    facts, s = total("scored_facts"), total("supported_facts")
    u, c = total("unsupported_facts"), total("contradicted_facts")
    sentences, scored = total("total_units"), total("substantive_units")
    words = sum(r.metrics["word_count"] for r in rows if r.metadata["units"])
    cited = total("cited_evidence_ids")
    attempts = sum("request_sha256" in r.metadata for r in rows)
    errors = sum("judge_error" in r.metadata for r in rows)
    reasons = Counter(r.metadata["skip_reason"] for r in rows if "skip_reason" in r.metadata)
    return {
        **_trajectory_metrics(rows),
        **_claim_metrics([u for row in rows for u in row.metadata["units"]]),
        "decisions": len(rows), "completion": rate(total("submitted"), len(rows)),
        "valid_submission_rate": rate(total("valid_submission"), len(rows)),
        "input_sentences": total("input_sentences"),
        "judge_error_counts": dict(Counter(r.metadata["judge_error"] for r in rows if "judge_error" in r.metadata)),
        "skip_counts": dict(reasons), "failed_decisions": sum(r.incomplete for r in rows),
        "judge_errors": errors, "judge_parse_rate": rate(attempts - errors, attempts),
        "fact_precision": rate(s, facts), "unsupported_rate": rate(u, facts),
        "contradiction_rate": rate(c, facts), "hallucination_rate": rate(u + c, facts),
        "fact_counts": {"supported": s, "unsupported": u, "contradicted": c,
                        "image_only": total("image_only_facts")},
        "missing_refs_by_verdict": {
            v: rate(sum(f["missing_evidence_ref"] for r in rows for unit in r.metadata["units"]
                        for f in unit["facts"] if f["verdict"] == v), total(v + "_facts"))
            for v in ("supported", "contradicted")
        },
        "missing_evidence_ref_rate": rate(total("missing_evidence_refs"), s + c),
        "sentence_pass_rate": rate(total("supported_units"), scored),
        "unit_verdict_counts": {**{v: total(v + "_units") for v in VERDICTS},
                                "not_applicable": sentences - scored},
        "fact_density": rate(total("supported_units"), sentences),
        "substantive_unit_rate": rate(scored, sentences),
        "grounded_facts_per_100_words": round(100 * s / words, 2) if words else None,
        "evidence_utilization_rate": rate(total("used_evidence_messages"), total("evidence_messages")),
        "citation_presence_rate": rate(sum(bool(r.metrics["cited_evidence_ids"]) for r in rows), len(rows)),
        "valid_citation_rate": rate(cited - total("unresolved_citations"), cited),
    }
