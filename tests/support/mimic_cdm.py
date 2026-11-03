"""Shared synthetic helpers extracted without changing their behavior."""
import csv
import json
from pathlib import Path
import pytest
from ama.data import load_dataset, validate_dataset
from ama.importers.mimic_cdm import LAB_COLUMNS, TABLES, import_mimic_cdm, score_mimic_cdm
from ama.runner import execute
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls, decision

def _csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

def _source(root):
    root.mkdir()
    rows = {
        "history_of_present_illness": [
            {"hadm_id": "1", "hpi": "right lower quadrant pain"},
            {"hadm_id": "2", "hpi": "right upper quadrant pain"}],
        "physical_examination": [
            {"hadm_id": "1", "pe": "tenderness A"},
            {"hadm_id": "2", "pe": "tenderness B"}],
        "laboratory_tests": [
            {"hadm_id": "1", "itemid": "100", "valuestr": "12", "ref_range_lower": "4",
             "ref_range_upper": "10"},
            {"hadm_id": "2", "itemid": "100", "valuestr": "19", "ref_range_lower": "4",
             "ref_range_upper": "10"}],
        "microbiology": [{"hadm_id": "1", "test_itemid": "9", "valuestr": "none",
                          "spec_itemid": "7"}],
        "radiology_reports": [
            {"hadm_id": "1", "note_id": "n1", "modality": "CT", "region": "Abdomen",
             "exam_name": "CT abdomen", "text": "finding A"},
            {"hadm_id": "2", "note_id": "n2", "modality": "CT", "region": "Abdomen",
             "exam_name": "CT abdomen", "text": "finding B"}],
        "discharge_diagnosis": [
            {"hadm_id": "1", "discharge_diagnosis": "appendicitis"},
            {"hadm_id": "2", "discharge_diagnosis": "cholecystitis"}],
        "discharge_procedures": [{"hadm_id": "1", "discharge_procedure": "appendectomy"}],
        "icd_diagnosis": [{"hadm_id": "1", "icd_diagnosis": "appendicitis"},
                          {"hadm_id": "2", "icd_diagnosis": "cholecystitis"}],
        "icd_procedures": [{"hadm_id": "1", "icd_code": "47", "icd_title": "appendectomy",
                            "icd_version": "9"}],
    }
    for name, columns in TABLES.items():
        _csv(root / f"{name}.csv", columns, rows[name])
    _csv(root / "lab_test_mapping.csv", LAB_COLUMNS, [
        {"itemid": "100", "label": "White blood cells", "fluid": "Blood",
         "category": "Hematology", "count": "2", "corresponding_ids": "[100]"}])
    (root / "pathology_ids.json").write_text(json.dumps({
        "appendicitis": [1], "cholecystitis": [2], "diverticulitis": [], "pancreatitis": []}))
    (root / "LICENSE.txt").write_text("credentialed test fixture")
    return root
