"""Shared synthetic helpers extracted without changing their behavior."""
import csv
import json
from pathlib import Path
import pytest
from ama.cli import main, _eval_run
from ama.data import load_dataset, validate_dataset
from ama.importers.symptom2disease import LABELS, SCORER, import_symptom2disease, score_symptom2disease
from ama.runner import execute
from ama.scorer import REGISTRY
from tests.support.fakes import FakeModel, decision

def source_csv(path: Path) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["Unnamed: 0", "label", "text"])
        writer.writeheader()
        writer.writerows([
            {"Unnamed: 0": "0", "label": "Psoriasis", "text": "  My skin is itchy.  "},
            {"Unnamed: 0": "1", "label": "Migraine", "text": "I have a headache."},
            {"Unnamed: 0": "2", "label": "", "text": "I feel tired."},
            {"Unnamed: 0": "3", "label": "Migraine", "text": " "},
            {"Unnamed: 0": "4", "label": "Migraine", "text": "I have a headache."},
        ])
    return path
