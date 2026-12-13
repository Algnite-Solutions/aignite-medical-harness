"""Scorer registry and shared turn-alignment helpers."""
from __future__ import annotations

from typing import Any

from .cxr_report import SCORER as CXR_REPORT_SCORER, score_mimic_cxr_report
from .cxr_report_v2 import SCORER as CXR_V2_SCORER, score_mimic_cxr_report_v2
from .data import Dataset
from .evaluation import Classification, Evaluator, RateMetric, score_open_qa
from .evaluation.evaluator import expected_rows
from .importers.medagentbench import score_medagentbench
from .importers.mimic_cdm import score_mimic_cdm, score_mimic_cdm_open
from .importers.rocov2 import SCORER as ROCOV2_SCORER, score_rocov2
from .importers.symptom2disease import SCORER as SYMPTOM2DISEASE_SCORER, score_symptom2disease
from .importers.vqa_rad import SCORER as VQA_RAD_SCORER, score_vqa_rad


def _rate(num: int | float, den: int) -> dict[str, Any]:
    return RateMetric(num=num, den=den).model_dump()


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


REGISTRY = {
    score_open_qa.name: score_open_qa,
    "closed_qa_choice": Evaluator([Classification()], name="closed_qa_choice", answer_field="choice"),
    "classification_top1": Evaluator([Classification()], name="classification_top1", answer_field="label"),
    "unscored": score_unscored,
    ROCOV2_SCORER: score_rocov2,
    VQA_RAD_SCORER: score_vqa_rad,
    "mimic_cdm": score_mimic_cdm,
    "mimic_cdm_open": score_mimic_cdm_open,
    SYMPTOM2DISEASE_SCORER: score_symptom2disease,
    CXR_REPORT_SCORER: score_mimic_cxr_report,
    CXR_V2_SCORER: score_mimic_cxr_report_v2,
    "medagentbench": score_medagentbench,
}
