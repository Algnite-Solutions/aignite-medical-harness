"""Synthetic CSV for Symptom2Disease importer tests."""
import csv
from pathlib import Path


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
