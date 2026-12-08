"""Scorer registry and shared turn-alignment helpers."""
from __future__ import annotations

from typing import Any

from .data import Dataset


def _rate(num: int | float, den: int) -> dict[str, Any]:
    return {"num": num, "den": den, "value": (num / den) if den else None}


def expected_rows(episode, decisions):
    """Missing/failed answers remain in the expected-turn denominator."""
    indexed = {row["turn_id"]: row for row in decisions.get(episode.id, [])}
    return [{"turn_id": turn.id, "decision": None, "termination": "not_executed",
             "model_calls": 0, "usage": None, "duration_ms": 0,
             **indexed.get(turn.id, {})} for turn in episode.turns]


def score_unscored(dataset: Dataset, decisions: dict[str, list[dict[str, Any]]], *, histories=None) -> dict[str, Any]:
    per = {}
    for ep in dataset.episodes:
        rows = expected_rows(ep, decisions)
        usage = [r["usage"] for r in rows if isinstance(r.get("usage"), dict)]
        per[ep.id] = {
            "completion": _rate(sum(1 for r in rows if r["decision"]), len(rows)),
            "terminations": sorted({r["termination"] for r in rows}),
            "model_calls": sum(r["model_calls"] for r in rows),
            "tokens": sum(u.get("total_tokens", 0) for u in usage) if usage else "unknown",
        }
    return {"scorer": "unscored", "per_episode": per, "aggregate": None}


from .cxr_report import SCORER as CXR_REPORT_SCORER, score_mimic_cxr_report
from .cxr_report_v2 import SCORER as CXR_V2_SCORER, score_mimic_cxr_report_v2
from .evaluation import (
    CLASSIFICATION_TOP1_SCORER,
    CLOSED_QA_CHOICE_SCORER,
    OPEN_QA_SCORER,
    score_classification,
    score_closed_qa_choice,
    score_open_qa,
)
from .importers.medagentbench import score_medagentbench
from .importers.medxpertqa_mm import score as score_medxpertqa_mm
from .importers.mimic_cdm import score_mimic_cdm
from .importers.rocov2 import SCORER as ROCOV2_SCORER, score_rocov2
from .importers.symptom2disease import SCORER as SYMPTOM2DISEASE_SCORER, score_symptom2disease
from .importers.vqa_rad import SCORER as VQA_RAD_SCORER, score_vqa_rad
from .medframeqa_score import score_medframeqa
from .pmc_vqa_score import SCORER as PMC_VQA_SCORER, score_pmc_vqa

REGISTRY = {
    OPEN_QA_SCORER: score_open_qa,
    CLOSED_QA_CHOICE_SCORER: score_closed_qa_choice,
    CLASSIFICATION_TOP1_SCORER: score_classification,
    "unscored": score_unscored,
    ROCOV2_SCORER: score_rocov2,
    VQA_RAD_SCORER: score_vqa_rad,
    PMC_VQA_SCORER: score_pmc_vqa,
    "medframeqa_v1": score_medframeqa,
    "medxpertqa_mm_v1": score_medxpertqa_mm,
    "mimic_cdm": score_mimic_cdm,
    SYMPTOM2DISEASE_SCORER: score_symptom2disease,
    CXR_REPORT_SCORER: score_mimic_cxr_report,
    CXR_V2_SCORER: score_mimic_cxr_report_v2,
    "medagentbench": score_medagentbench,
}
