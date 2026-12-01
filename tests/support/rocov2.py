"""Shared synthetic helpers extracted without changing their behavior."""
import csv
import json
from pathlib import Path
import pytest
from PIL import Image
from ama.cli import main
from ama.data import load_dataset, validate_dataset
from ama.importers.rocov2 import import_rocov2
from ama.scorer import score_rocov2

def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def source_fixture(tmp_path: Path) -> Path:
    source = tmp_path / "source"
    images = source / "test"
    images.mkdir(parents=True)
    for image_id, color in (("ROCO_test_001", "red"), ("ROCO_test_002", "blue")):
        Image.new("RGB", (4, 4), color).save(images / f"{image_id}.jpg", format="JPEG")
    write_csv(source / "test_captions.csv", ["ID", "Caption"], [
        {"ID": "ROCO_test_001", "Caption": "CT chest axial view."},
        {"ID": "ROCO_test_002", "Caption": "T2 weighted MRI."},
    ])
    write_csv(source / "test_concepts_manual.csv", ["ID", "CUIs"], [
        {"ID": "ROCO_test_001", "CUIs": "C0040405;C0000001"},
        {"ID": "ROCO_test_002", "CUIs": "C0024485"},
    ])
    write_csv(source / "license_information.csv", ["ID", "PMCID", "Attribution", "Link"], [
        {"ID": "ROCO_test_001", "PMCID": "PMC1", "Attribution": "CC BY A", "Link": "https://example/1"},
        {"ID": "ROCO_test_002", "PMCID": "PMC2", "Attribution": "CC BY-NC B", "Link": "https://example/2"},
    ])
    write_csv(source / "cui_mapping.csv", ["CUI", "Canonical name"], [
        {"CUI": "C0040405", "Canonical name": "CT"},
        {"CUI": "C0000001", "Canonical name": "Finding"},
        {"CUI": "C0024485", "Canonical name": "MRI"},
    ])
    return source
