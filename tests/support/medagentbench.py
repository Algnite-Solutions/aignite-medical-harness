"""Shared synthetic helpers extracted without changing their behavior."""
import json
from pathlib import Path
from urllib.parse import urlsplit
import pytest
from ama.data import load_dataset, validate_dataset
from ama.importers import medagentbench as med
from ama.runner import execute
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls, decision

@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    data = root / "data/medagentbench"
    grader = root / "src/server/tasks/medagentbench"
    data.mkdir(parents=True)
    grader.mkdir(parents=True)
    tasks = [{"id": f"task{task}_{sample}", "instruction": "Inspect patient P1.",
              "context": "It's 2023-11-13T10:15:00+00:00 now." if task != 1 else "",
              "eval_MRN": "PRIVATE_MRN", **({"sol": ["PRIVATE_ANSWER"]} if task == 1 else {})}
             for task in range(1, 11) for sample in range(1, 31)]
    med._json(data / "test_data_v2.json", tasks)
    med._json(data / "funcs_v1.json", [{"name": "GET Patient"}])
    # Copying must never import or execute reference code.
    (grader / "refsol.py").write_text("raise RuntimeError('must not execute grader')\n")
    (grader / "utils.py").write_text("raise RuntimeError('must not execute utils')\n")
    (root / "LICENSE").write_text("fixture license")
    return root

@pytest.fixture
def resources():
    return {
        "Patient": [
            {"resourceType": "Patient", "id": "P1", "identifier": [{"system": "mrn", "value": "M1"}],
             "name": [{"family": "Example", "given": ["Alice"]}], "birthDate": "1980-02-29"},
            {"resourceType": "Patient", "id": "P2", "identifier": [{"value": "M2"}]},
        ],
        "Observation": [
            {"resourceType": "Observation", "id": "O1", "subject": {"reference": "Patient/P1"},
             "code": {"coding": [{"system": "lab", "code": "GLU", "display": "Glucose"}]},
             "effectiveDateTime": "2023-11-13T10:15:00.123+08:00", "status": "final",
             "valueQuantity": {"value": 4.25, "unit": "mmol/L", "system": "ucum", "code": "mmol/L",
                               "comparator": "<"},
             "referenceRange": [{"low": {"value": 3.9}, "high": {"value": 6.1}}]},
            {"resourceType": "Observation", "id": "O2",
             "subject": {"reference": "http://example/fhir/Patient/P1/_history/1"},
             "code": {"text": "Glucose", "coding": [{"code": "GLU"}]},
             "effectiveDateTime": "2023-11-12T09:00:00+00:00", "valueQuantity": {"value": 93, "unit": "mg/dL"}},
            {"resourceType": "Observation", "id": "O3", "subject": {"reference": "Patient/P1"},
             "code": {"text": "BP"}, "valueString": "118/77 mmHg"},
        ],
    }

def write_snapshot(folder, resources):
    folder.mkdir()
    stats = {}
    for kind, rows in resources.items():
        path = folder / f"{kind}.jsonl"
        med._jsonl(path, rows)
        stats[kind] = {"count": len(rows), "total": len(rows), "pages": 1,
                       "received": len(rows), "sha256": med._sha(path)}
    med._json(folder / "metadata.json", {"schema": med.SNAPSHOT_SCHEMA, "complete": True,
              "fhir_base": "http://example/fhir/", "exported_at": "2026-10-05T00:00:00+00:00",
              "resources": stats})
    return folder

@pytest.fixture
def snapshot(tmp_path, resources):
    return write_snapshot(tmp_path / "snapshot", resources)

def medication(**fields):
    return {"order_type": "medication", "patient_id": "P1",
            "code": {"system": "http://hl7.org/fhir/sid/ndc", "code": "40032-917-01"},
            "authored_at": "2023-11-13T10:15:00+00:00", "status": "active", "intent": "order",
            "dose": {"value": 20, "unit": "mEq"}, "route": "oral", **fields}

def service(kind="test", **fields):
    return {"order_type": kind, "patient_id": "P1",
            "code": {"system": "http://loinc.org", "code": "2823-3"},
            "authored_at": "2023-11-13T10:15:00+00:00", "status": "active", "intent": "order",
            "priority": "stat", **fields}

def observation(**fields):
    return {"patient_id": "P1", "code": "BP", "value": "118/77", "unit": "mmHg",
            "observed_at": "2023-11-13T10:15:00+00:00", "category": "vital-signs",
            "status": "final", **fields}


def golden():
    answers = {1: {"mrn": "M1"}, 2: {"age": 43}, 3: {"completed": True}, 4: {"value": 1.2},
               5: {"completed": True}, 6: {"value": 4.25}, 7: {"value": 4.25},
               8: {"completed": True}, 9: {"completed": True},
               10: {"value": 7.0, "observed_at": "2023-11-01T00:00:00+00:00"}}
    actions = {task: [] for task in answers}
    actions[3] = [("record_observation", {"observation": observation()})]
    actions[5] = [("submit_order", {"order": medication(code={"system": "http://hl7.org/fhir/sid/ndc", "code": "0338-1715-40"},
                   dose={"value": 2, "unit": "g"}, rate={"value": 2, "unit": "h"}, route="IV")})]
    actions[8] = [("submit_order", {"order": service("referral", code={"system": "http://snomed.info/sct", "code": "306181000000106"}, note=med._SBAR)})]
    actions[9] = [("submit_order", {"order": medication()}),
                  ("submit_order", {"order": service(occurrence_at="2023-11-14T08:00:00+00:00")})]
    return answers, actions
