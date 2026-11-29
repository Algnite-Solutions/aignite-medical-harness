"""Compatibility entry point for the frozen four-option PMC-VQA scorer."""

from .choice_score import choice_reference, evaluate_choices, single_turn_report
from .data import Dataset

SCORER = "pmc_vqa_choice_v1"
LABELS = ("A", "B", "C", "D")


def _reference(target):
    if target.get("options") != list(LABELS):
        raise ValueError("invalid PMC-VQA options")
    return choice_reference(target)


def score_pmc_vqa(dataset: Dataset, decisions: dict, *, histories=None) -> dict:
    per_episode, aggregate = evaluate_choices(
        dataset, decisions, _reference, task="PMC-VQA", single_turn=True,
    )
    return single_turn_report(SCORER, per_episode, aggregate, include_execution=True)
