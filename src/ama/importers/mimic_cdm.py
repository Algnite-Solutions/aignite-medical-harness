"""Import credentialed MIMIC-IV-Ext-CDM v1.1 into paired interactive AMA tasks.

No patient records are bundled with this package. The importer reads an existing,
authorized local copy and writes only to the caller's chosen output directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

from ..data import validate_dataset
from ..dataset_card import write_dataset_cards
from ..tools import Tool, ToolResult

SOURCE_URL = "https://physionet.org/content/mimic-iv-ext-cdm/1.1/"
PATHOLOGIES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")
ANSWER_MODES = ("classification", "open_qa")
PAIRED_PROTOCOL = "mimic_cdm_paired_interactive_v1"
SAMPLE_PER_CLASS = 25
SAMPLE_SEED = 42
QUESTION = "What is the single most likely diagnosis?"
TABLES = {
    "history_of_present_illness": ("hadm_id", "hpi"),
    "physical_examination": ("hadm_id", "pe"),
    "laboratory_tests": ("hadm_id", "itemid", "valuestr", "ref_range_lower", "ref_range_upper"),
    "microbiology": ("hadm_id", "test_itemid", "valuestr", "spec_itemid"),
    "radiology_reports": ("hadm_id", "note_id", "modality", "region", "exam_name", "text"),
    "discharge_diagnosis": ("hadm_id", "discharge_diagnosis"),
    "discharge_procedures": ("hadm_id", "discharge_procedure"),
    "icd_diagnosis": ("hadm_id", "icd_diagnosis"),
    "icd_procedures": ("hadm_id", "icd_code", "icd_title", "icd_version"),
}
LAB_COLUMNS = ("itemid", "label", "fluid", "category", "count", "corresponding_ids")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _table(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(columns):
            raise ValueError(f"{path.name}: expected columns {columns}, found {reader.fieldnames}")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{path.name}: malformed CSV row")
    return rows


def _one(rows: list[dict[str, str]], name: str) -> dict[str, str]:
    result = {}
    for row in rows:
        hadm = row["hadm_id"]
        if hadm in result:
            raise ValueError(f"{name}: duplicate admission {hadm}")
        result[hadm] = row[next(key for key in row if key != "hadm_id")]
    return result


def _group(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["hadm_id"]].append(row)
    return grouped


def _interactive_episode(case: dict) -> dict:
    evidence = [{"id": "hpi", "type": "history", "text": case["hpi"]}]
    return {"id": case["hadm_id"], "turns": [{"id": "t1", "evidence": evidence, "observation": QUESTION}]}


def balanced_ids(answers: dict[str, str], per_class: int, seed: int) -> list[str]:
    if per_class < 1:
        raise ValueError("per_class must be positive")
    groups = {label: [] for label in PATHOLOGIES}
    for admission, label in answers.items():
        groups[label].append(admission)
    rng = random.Random(seed)
    selected = []
    for label, candidates in groups.items():
        if len(candidates) < per_class:
            raise ValueError(f"{label}: only {len(candidates)} cases; need {per_class}")
        selected.extend(rng.sample(sorted(candidates), per_class))
    rng.shuffle(selected)
    return selected


def task_instructions(mode: str) -> str:
    response = ("Choose exactly one label from " + ", ".join(PATHOLOGIES) + "."
                if mode == "classification" else "Give one diagnosis in free text.")
    return (
        "Review this de-identified abdominal case for research evaluation. "
        "Start with the presenting history. Request examination, laboratory results, "
        "and imaging reports as needed before answering. "
        f"{response} Put only that diagnosis in answer as a JSON string. "
        "Do not include alternatives or a treatment plan.\n"
    )


_PRIMARY = re.compile(r"^(?:(?:primary|principal|final|discharge)(?:\s+(?:diagnos[ie]s|dx))?"
                      r"|diagnos[ie]s)\b\s*(?:[:;\-]\s*|$)", re.I)
_SECONDARY = re.compile(r"\b(?:secondary|other)(?:\s+(?:diagnos[ie]s|dx|conditions))?\s*(?::|$)", re.I)
_BULLET = re.compile(r"^\s*(?:[-*#]+|\d+[.)])\s*")


def primary_diagnosis(document: str, label: str) -> tuple[str, list[str]]:
    """Take the first documented primary entry, never substitute the cohort label.

    Keep the original in the hidden target for review. A second unmarked line
    could be a continuation or a comorbidity, so flag the boundary explicitly.
    """
    entries = []
    flags = []
    for raw in document.splitlines():
        line = _BULLET.sub("", raw).strip()
        if not line.strip("_.=:- "):
            continue
        if heading := _PRIMARY.match(line):
            if "diagnoses" in heading[0].lower():
                flags.append("plural_heading")
            line = line[heading.end():]
        secondary = _SECONDARY.search(line)
        if secondary:
            line = line[:secondary.start()].rstrip(" ,;.-")
        if (not entries and (line.endswith(":") or line.casefold().endswith(" diagnoses"))
                and not any(p in line.casefold() for p in PATHOLOGIES)):
            flags.append("unrecognized_heading")
        elif line:
            entries.append(_BULLET.sub("", line))
        if secondary:
            break
    if not entries or not entries[0].strip():
        raise ValueError("missing primary discharge diagnosis")
    primary = entries[0].rstrip(":")
    if len(entries) > 1:
        flags.append("unclear_line_boundary")
        # Join obvious line wraps only. Never concatenate a list of diagnoses.
        if ((len(primary.split()) == 1 and not any(p in primary.casefold() for p in PATHOLOGIES)
             and any(p in entries[1].casefold() for p in PATHOLOGIES))
                or re.search(r"\b(with|due to|and|of|by|without)$", primary, re.I)
                or re.match(r"^(with|without|complicated by|due to)\b", entries[1], re.I)):
            primary += " " + entries[1]
    # Keep descriptive modifiers, excluding a second explicitly listed diagnosis.
    clauses = re.split(r"\s+and\s+|[,;]\s*", primary, maxsplit=1, flags=re.I)
    if len(clauses) == 2 and any(p in clauses[0].casefold() for p in PATHOLOGIES):
        first, rest = clauses
        flags.append("multiple_clauses")
        if primary[len(first)] == ";" or any(
                p in rest.casefold() and p not in first.casefold() for p in PATHOLOGIES):
            primary = first
    if {p for p in PATHOLOGIES if p in primary.casefold()} != {label}:
        flags.append("pathology_mismatch")
    if re.search(r"\?|;|\b(?:possible|suspected|versus|vs|rule out)\b", primary, re.I):
        flags.append("ambiguous_primary")
    return primary, list(dict.fromkeys(flags))


def _write_answer_task(folder: Path, mode: str, answers: dict[str, str], discharge: dict[str, str]) -> None:
    """Bind the hidden answer key to the exact task shown to the model."""
    instructions = task_instructions(mode)
    (folder / "instructions.txt").write_text(instructions, encoding="utf-8")
    binding = hashlib.sha256(instructions.encode()).hexdigest()
    rows = []
    for admission, label in answers.items():
        question = {"answer": label, "evaluator": mode, "instructions_sha256": binding}
        if mode == "classification":
            question["labels"] = list(PATHOLOGIES)
        else:
            document = discharge[admission]
            primary, flags = primary_diagnosis(document, label)
            question.update(answer=primary, source_reference=document, review_flags=flags,
                            coarse={"answer": label, "labels": list(PATHOLOGIES)})
        rows.append({"id": admission, "turns": {"t1": question}})
    _write_jsonl(folder / "targets.jsonl", rows)
    answer = {"enabled": True}
    if mode == "open_qa":
        answer.update(judge_model="dgx-qwen36", judge_prompt="rubric")
        _write_json(folder / "eval.medval_risk.json", {"answer": {
            "enabled": True, "judge_model": "dgx-medval-4b", "judge_prompt": "medval_risk",
        }})
    _write_json(folder / "eval.json", {"answer": answer})


def _write_paired(out: Path, *, cases: list[dict], labels: dict[str, str], discharge: dict[str, str],
                  mapping: list[dict],
                  license_file: Path, sampling: str, per_class: int | None, seed: int) -> None:
    """Write both answer tasks from the same ordered admissions, without intermediate datasets."""
    answers = {case["hadm_id"]: labels[case["hadm_id"]] for case in cases}
    selected = list(answers)
    splits = {"all": selected}
    if sampling == "all":
        counts = Counter(answers.values())
        if all(counts[label] >= SAMPLE_PER_CLASS for label in PATHOLOGIES):
            splits["sample"] = balanced_ids(answers, SAMPLE_PER_CLASS, SAMPLE_SEED)
    elif sampling == "balanced_random" and per_class == SAMPLE_PER_CLASS and seed == SAMPLE_SEED:
        splits["sample"] = selected
    episodes = [_interactive_episode(case) for case in cases]

    if out.exists():
        raise FileExistsError(f"benchmark output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = out.parent / f".mimic_cdm_import_{uuid4().hex}"
    staging.mkdir()
    try:
        for mode in ANSWER_MODES:
            folder = staging / mode
            folder.mkdir()
            _write_json(folder / "dataset.json", {"schema": "ama-dataset", "name": mode, "splits": splits})
            _write_jsonl(folder / "episodes.jsonl", episodes)
            _write_jsonl(folder / "cases.jsonl", cases)
            _write_json(folder / "lab_mapping.json", mapping)
            _write_json(folder / "tool_data_files.json", ["cases.jsonl", "lab_mapping.json"])
            _write_answer_task(folder, mode, answers, discharge)
            shutil.copyfile(license_file, folder / "LICENSE.txt")
            write_dataset_cards(
                folder, name=mode, source=SOURCE_URL,
                license_name="PhysioNet Credentialed Health Data License 1.5.0",
                purpose_en=f"Interactive diagnosis with {mode} answers.",
                purpose_zh=f"交互式腹部疾病诊断，作答方式为 {mode}。",
                construction_en="Both tasks use the same cases and tools. Only classification lists the labels.",
                construction_zh="两种任务使用相同病例和工具，仅分类任务列出候选疾病。",
                episodes=len(selected), turns=len(selected), evidence=len(selected),
                scorer=mode, targets=len(selected),
                limitations_en=("The cohort covers four pathologies. Examination text can reflect later care. "
                                "Only the diagnosis is scored. Ambiguous diagnoses need blinded review."),
                limitations_zh=("源数据仅含四种疾病。查体文本可能反映后续诊疗。仅评测诊断，"
                                "含糊的诊断需要盲态临床复核。"),
            )
            problems = validate_dataset(folder)
            if problems:
                raise ValueError(f"invalid generated dataset: {problems}")
        benchmark = {
            "protocol": PAIRED_PROTOCOL, "seed": seed if per_class is not None else None,
            "sampling": sampling, "per_class": per_class, "episode_ids": selected,
            "excluded_admissions": 0, "variants": list(ANSWER_MODES),
        }
        if "sample" in splits:
            benchmark["sample"] = {"seed": SAMPLE_SEED, "per_class": SAMPLE_PER_CLASS,
                                   "episode_ids": splits["sample"]}
        _write_json(staging / "benchmark.json", benchmark)
        staging.rename(out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def import_mimic_cdm(source: Path, out: Path, *, limit: int | None = None,
                     ids: list[str] | None = None, per_class: int | None = None,
                     seed: int = SAMPLE_SEED) -> dict:
    """Import all admissions into out/{classification,open_qa} unless a subset is requested."""
    source, out = Path(source), Path(out)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    if per_class is not None and (ids is not None or limit is not None):
        raise ValueError("--per-class cannot be combined with --limit or --id")
    tables = {name: _table(source / f"{name}.csv", columns) for name, columns in TABLES.items()}
    mapping = _table(source / "lab_test_mapping.csv", LAB_COLUMNS)
    pathology = json.loads((source / "pathology_ids.json").read_text(encoding="utf-8"))
    if set(pathology) != set(PATHOLOGIES):
        raise ValueError("unexpected pathology labels")
    labels_by_id: dict[str, str] = {}
    for label, admission_ids in pathology.items():
        for hadm in admission_ids:
            key = str(hadm)
            if key in labels_by_id:
                raise ValueError(f"admission in multiple pathology groups: {key}")
            labels_by_id[key] = label
    hpi = _one(tables["history_of_present_illness"], "history_of_present_illness")
    pe = _one(tables["physical_examination"], "physical_examination")
    discharge = _one(tables["discharge_diagnosis"], "discharge_diagnosis")
    expected = set(hpi)
    if not expected or set(pe) != expected or set(discharge) != expected or set(labels_by_id) != expected:
        raise ValueError("HPI, examination, discharge diagnosis, and pathology IDs do not match")
    grouped = {name: _group(rows) for name, rows in tables.items() if name not in
               {"history_of_present_illness", "physical_examination", "discharge_diagnosis"}}
    if any(set(rows) - expected for rows in grouped.values()):
        raise ValueError("source table references unknown admission")
    lab_labels = {r["itemid"]: r["label"] for r in mapping if r["itemid"]}
    if set(r["itemid"] for r in tables["laboratory_tests"]) - set(lab_labels):
        raise ValueError("laboratory result has no mapping")
    selected = sorted(expected, key=int) if ids is None else list(dict.fromkeys(ids))
    if set(selected) - expected:
        raise ValueError(f"unknown admission IDs: {sorted(set(selected) - expected)}")
    if limit is not None:
        selected = selected[:limit]
    if per_class is not None:
        selected = balanced_ids(labels_by_id, per_class, seed)
    if not selected:
        raise ValueError("no admissions selected")
    cases = [{"hadm_id": hadm, "hpi": hpi[hadm], "pe": pe[hadm],
              "labs": grouped["laboratory_tests"].get(hadm, []),
              "microbiology": grouped["microbiology"].get(hadm, []),
              "imaging": grouped["radiology_reports"].get(hadm, [])} for hadm in selected]
    counts = {name: len(rows) for name, rows in tables.items()}
    counts["lab_test_mapping"] = len(mapping)
    sampling = "explicit_ids" if ids is not None or limit is not None else "all"
    _write_paired(out, cases=cases, labels=labels_by_id, discharge=discharge, mapping=mapping,
                  license_file=source / "LICENSE.txt", per_class=per_class, seed=seed,
                  sampling="balanced_random" if per_class is not None else sampling)
    return {"admissions": len(selected), "outputs": [str(out / mode) for mode in ANSWER_MODES],
            "source_row_counts": counts}


def load_cases(folder: Path) -> dict:
    cases = {}
    with (folder / "cases.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            case = json.loads(line)
            if case["hadm_id"] in cases:
                raise ValueError(f"duplicate case data: {case['hadm_id']}")
            cases[case["hadm_id"]] = case
    mapping = json.loads((folder / "lab_mapping.json").read_text(encoding="utf-8"))
    return {"cases": cases, "mapping": mapping}


def make_case_tools(data: dict, episode_id: str) -> list[Tool]:
    """Bind trusted built-in retrieval tools to one admission, never to targets."""
    case = data["cases"][episode_id]
    mapping = {row["itemid"]: row for row in data["mapping"] if row["itemid"]}

    def physical_examination() -> ToolResult:
        return ToolResult(f"Physical examination:\n{case['pe']}",
                          evidence_ids=["physical-examination"])

    def laboratory_results() -> ToolResult:
        results = []
        for row in case["labs"]:
            itemid = row["itemid"]
            detail = mapping[itemid]
            results.append({"evidence_id": f"lab-{itemid}", "itemid": itemid,
                            "label": detail["label"], "fluid": detail["fluid"],
                            "category": detail["category"], "value": row["valuestr"],
                            "ref_range_lower": row["ref_range_lower"],
                            "ref_range_upper": row["ref_range_upper"]})
        return ToolResult(json.dumps({"evidence_id": "laboratory-tests", "results": results},
                                     ensure_ascii=False),
                          evidence_ids=["laboratory-tests", *[r["evidence_id"] for r in results]])

    def microbiology() -> ToolResult:
        if not case["microbiology"]:
            return ToolResult("No microbiology results available for this admission.",
                              evidence_ids=["microbiology"])
        return ToolResult(json.dumps({"results": case["microbiology"]}, ensure_ascii=False),
                          evidence_ids=["microbiology"])

    reports = {f"imaging-{index}": row for index, row in enumerate(case["imaging"], 1)}

    def list_imaging() -> ToolResult:
        return ToolResult(json.dumps({"reports": [
            {"report_id": report_id, "modality": row["modality"],
             "region": row["region"], "exam_name": row["exam_name"]}
            for report_id, row in reports.items()]}, ensure_ascii=False))

    def imaging(report_id: str) -> ToolResult:
        if report_id not in reports:
            raise ValueError("unknown imaging report ID; use list_imaging")
        row = reports[report_id]
        return ToolResult(json.dumps({"evidence_id": report_id, "report_id": report_id,
                                      "modality": row["modality"],
                                      "region": row["region"], "exam_name": row["exam_name"],
                                      "text": row["text"]}, ensure_ascii=False),
                          evidence_ids=[report_id])

    object_schema = {"type": "object", "properties": {}, "additionalProperties": False}
    return [
        Tool("physical_examination", "Request the patient's physical examination.", object_schema,
             physical_examination),
        Tool("laboratory_results", "Read all available laboratory results for this admission, including blood, urine, and other fluids.",
             object_schema, laboratory_results),
        Tool("microbiology", "Request the available microbiology results.", object_schema, microbiology),
        Tool("list_imaging", "List available imaging reports and their IDs without revealing report findings.",
             object_schema, list_imaging),
        Tool("imaging", "Read one imaging report by report_id from list_imaging.",
             {"type": "object", "properties": {"report_id": {"type": "string"}},
              "required": ["report_id"], "additionalProperties": False}, imaging),
    ]


def configure_cli(parser):
    parser.description = "Import paired interactive tasks under OUT/classification and OUT/open_qa"
    parser.add_argument("--limit", type=int, help="small deterministic subset for local verification")
    parser.add_argument("--id", action="append", dest="ids", help="select one admission ID")
    parser.add_argument("--per-class", type=int, help="sample this many cases per label (default: all cases)")
    parser.add_argument("--seed", type=int, default=SAMPLE_SEED, help="random seed for --per-class")


def import_from_cli(args):
    return import_mimic_cdm(args.source, args.out, limit=args.limit, ids=args.ids,
                            per_class=args.per_class, seed=args.seed)


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Import MIMIC-IV-Ext-CDM into paired AMA tasks")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new directory for both tasks")
    configure_cli(parser)
    print(json.dumps(import_from_cli(parser.parse_args(argv)), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
