"""Import the text-only AgentClinic-MedQA OSCE cases into AMA."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unicodedata
from contextvars import ContextVar
from pathlib import Path

from ..data import validate_dataset
from ..recorder import write_json

BENCHMARK = "agentclinic-medqa"
SCORER = "agentclinic_medqa_exact_v1"
VARIANT_SCORER = "agentclinic_exact_v1"
REVISION = "b6fbe22300e99a267a7ac94eaa465ab552eef741"
SOURCE_FILE = "agentclinic_medqa_extended.jsonl"
SOURCE_SHA256 = "d35d276481f3810f0fcb920c72f10b629ec4266d85ce5f8db1ae56467c9a5a34"
COHORT = "source-order-dev5-eval10-v1"
ROLE_FILE = "agentclinic_roles.jsonl"
TURN = "t1"
DEV_COUNT = 5
EVAL_COUNT = 10
MAX_CALLS = 20
role_model = ContextVar("agentclinic_role_model", default=None)
research_tool = ContextVar("agentclinic_research_tool", default=None)
INSTRUCTIONS = """You are the doctor in a simulated diagnosis task. You begin with only the presenting complaint.
On your first response, make an ask_patient tool call with one focused question. After each tool result, decide
whether to ask a follow-up question, use request_test to ask for one examination or test, or submit a diagnosis.
Make only one tool call per response. Unavailable information supplies no evidence about the patient.
Submit the final AMA Decision by your last allowed model call. Put the proposed diagnosis in the diagnosis field
inside the answer object, keep citations and reasoning_summary at the top level, and use a null answer to abstain.
"""


def configure_cli(parser):
    parser.description = "Import AgentClinic-MedQA OSCE JSONL and freeze the development and pilot splits."


def import_from_cli(args):
    return import_agentclinic(args.source, args.out)


def _write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def osce_fields(case):
    opening = case["Objective_for_Doctor"]
    diagnosis = case["Correct_Diagnosis"]
    patient = case["Patient_Actor"]
    exams = case["Physical_Examination_Findings"]
    tests = case["Test_Results"]
    if not all(isinstance(value, str) and value.strip() for value in (opening, diagnosis)):
        raise ValueError("opening and diagnosis must be nonempty strings")
    if not all(isinstance(value, dict) for value in (patient, exams, tests)):
        raise ValueError("patient, examination and test fields must be objects")
    return opening.strip(), diagnosis.strip(), patient, exams, tests


def import_agentclinic(source: Path, out: Path):
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output already exists: {out}")
    if source.is_dir():
        source = source / SOURCE_FILE
    blob = source.read_bytes()
    source_hash = hashlib.sha256(blob).hexdigest()
    episodes, roles, targets = [], [], []
    pilot_cases = set()
    for line_number, line in enumerate(blob.decode("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)["OSCE_Examination"]
            opening, diagnosis, patient, exams, tests = osce_fields(case)
            if len(episodes) < DEV_COUNT + EVAL_COUNT:
                case_key = json.dumps([opening, patient, exams, tests], sort_keys=True)
                if case_key in pilot_cases:
                    raise ValueError("duplicate case in the ordered pilot selection")
                pilot_cases.add(case_key)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source.name}:{line_number}: invalid OSCE case ({type(exc).__name__})") from exc
        case_id = f"agentclinic-medqa-{line_number:04d}"
        episodes.append({"id": case_id, "turns": [{"id": TURN, "evidence": [
            {"id": "presentation", "type": "presenting_complaint", "text": opening.strip()},
        ]}]})
        roles.append({"id": case_id, "patient": patient, "exams": exams, "tests": tests})
        targets.append({"id": case_id, "turns": {TURN: {"answer": {"diagnosis": diagnosis.strip()}}}})
    if len(episodes) < DEV_COUNT + EVAL_COUNT:
        raise ValueError(f"AgentClinic pilot needs at least {DEV_COUNT + EVAL_COUNT} cases")
    ids = [episode["id"] for episode in episodes]
    splits = {"development": ids[:DEV_COUNT], "pilot": ids[DEV_COUNT:DEV_COUNT + EVAL_COUNT], "all": ids}
    report = {"source_file": source.name, "source_sha256": source_hash,
              "upstream_revision": REVISION if source_hash == SOURCE_SHA256 else None,
              "n_imported": len(ids), "development_ids": splits["development"], "pilot_ids": splits["pilot"],
              "selection": COHORT, "scorer": SCORER}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ama-agentclinic-", dir=out.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        write_json(stage / "dataset.json", {"schema": "ama-dataset", "name": BENCHMARK, "splits": splits})
        _write_rows(stage / "episodes.jsonl", episodes)
        _write_rows(stage / "targets.jsonl", targets)
        _write_rows(stage / ROLE_FILE, roles)
        (stage / "instructions.txt").write_text(INSTRUCTIONS, encoding="utf-8")
        write_json(stage / "eval.json", {"scorer": SCORER})
        write_json(stage / "import_report.json", report)
        write_json(stage / "cohort-lock.json", {"schema": "ama-regression-cohort-v1", "benchmark": BENCHMARK,
                   "suite": "sample", "version": COHORT, "scorer": SCORER, "episode_ids": splits["pilot"],
                   "source_sha256": source_hash})
        errors = validate_dataset(stage)
        if errors:
            raise ValueError("invalid AgentClinic dataset: " + "; ".join(errors))
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"output already exists: {out}")
        stage.rename(out)
    return report


def diagnosis_text(decision):
    answer = decision.get("answer") if isinstance(decision, dict) else None
    value = answer.get("diagnosis") if isinstance(answer, dict) and set(answer) == {"diagnosis"} else None
    return value.strip() if isinstance(value, str) and value.strip() else None


def score_exact(dataset, decisions, *, histories=None, scorer=SCORER):
    """Offline label match for AMA eval. The research pilot uses a semantic Moderator."""
    from ..scorer import _rate, expected_rows

    per_episode = {}
    for episode in dataset.episodes:
        row, = expected_rows(episode, decisions)
        reference = diagnosis_text(dataset.targets[episode.id].turns[TURN])
        if reference is None:
            raise ValueError(f"invalid reference for {episode.id}")
        diagnosis = diagnosis_text(row["decision"])
        correct = diagnosis is not None and _normalized_diagnosis(diagnosis) == _normalized_diagnosis(reference)
        per_episode[episode.id] = {"diagnosis": diagnosis, "correct": correct, "termination": row["termination"]}
    return {"scorer": scorer, "per_episode": per_episode, "aggregate": {
        "exact_diagnosis_match": _rate(sum(row["correct"] for row in per_episode.values()), len(per_episode)),
    }}


def _normalized_diagnosis(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())
