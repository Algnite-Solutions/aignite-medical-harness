"""Dataset scorers and diagnostics for runs without a scoring protocol."""
from __future__ import annotations

from typing import Any

from .cxr_report import CXRReportScorer
from .cxr_report_v2 import CXRAssertionScorer
from .data import Dataset
from .evaluation import BaseScorer, ClassificationScorer, ClosedQAChoiceScorer, OpenQAScorer, RateMetric
from .evaluation.base import Decisions
from .evaluation.turns import expected_rows
from .importers.medagentbench import MedAgentBenchScorer
from .importers.mimic_cdm import MimicCDMScorer
from .importers.rocov2 import ROCOv2Scorer
from .importers.symptom2disease import Symptom2DiseaseScorer
from .importers.vqa_rad import VQARadScorer

REGISTRY: dict[str, BaseScorer] = {
    scorer.name: scorer
    for scorer in (
        OpenQAScorer(),
        ClosedQAChoiceScorer(),
        ClassificationScorer(),
        ROCOv2Scorer(),
        VQARadScorer(),
        MimicCDMScorer(),
        Symptom2DiseaseScorer(),
        CXRReportScorer(),
        CXRAssertionScorer(),
        MedAgentBenchScorer(),
    )
}


def unscored_summary(dataset: Dataset, decisions: Decisions) -> dict[str, Any]:
    """Report runtime diagnostics without assigning a score to an unlabelled run."""
    per = {}
    for ep in dataset.episodes:
        rows = expected_rows(ep, decisions)
        usage = [r["usage"] for r in rows if isinstance(r.get("usage"), dict)]
        per[ep.id] = {
            "completion": RateMetric(num=sum(bool(r["decision"]) for r in rows), den=len(rows)).model_dump(),
            "terminations": sorted({r["termination"] for r in rows}),
            "model_calls": sum(r["model_calls"] for r in rows),
            "tokens": sum(u.get("total_tokens", 0) for u in usage) if usage else "unknown",
        }
    return {"scorer": "unscored", "per_episode": per, "aggregate": {}}
