"""Import credentialed MIMIC-IV-Ext-CDM v1.1 into two AMA workflows.

No patient records are bundled with this package. The importer reads an existing,
authorized local copy and writes only to the caller's chosen output directory.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..data import Dataset
from ..dataset_card import write_dataset_cards
from ..evaluation import BaseScorer, ChoiceEvaluator, LLMJudge, RateMetric, ScorerReport, score_open_qa
from ..evaluation.base import Decisions
from ..evaluation.turns import iter_turns
from ..tools import Tool, ToolResult

SOURCE_URL = "https://physionet.org/content/mimic-iv-ext-cdm/1.1/"
PATHOLOGIES = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")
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


def _lab_lines(rows: list[dict[str, str]], labels: dict[str, str]) -> str:
    return "\n".join(f"{labels.get(r['itemid'], r['itemid'])} [{r['itemid']}]: {r['valuestr']}"
                     + (f" (reference {r['ref_range_lower']}–{r['ref_range_upper']})"
                        if r["ref_range_lower"] or r["ref_range_upper"] else "") for r in rows)


def _full_episode(hadm: str, case: dict, labels: dict[str, str]) -> dict:
    evidence = [{"id": "hpi", "type": "history", "text": case["hpi"]},
                {"id": "physical-examination", "type": "examination", "text": case["pe"]},
                {"id": "laboratory-tests", "type": "laboratory",
                 "text": _lab_lines(case["labs"], labels)}]
    if case["microbiology"]:
        evidence.append({"id": "microbiology", "type": "microbiology",
                         "text": "\n".join(f"Test {r['test_itemid']}, specimen {r['spec_itemid']}: {r['valuestr']}"
                                           for r in case["microbiology"])})
    for index, row in enumerate(case["imaging"], 1):
        evidence.append({"id": f"imaging-{index}", "type": "radiology",
                         "text": f"{row['modality']} {row['region']} — {row['exam_name']} "
                                 f"(note {row['note_id']}):\n{row['text']}"})
    return {"id": hadm, "turns": [{"id": "t1", "evidence": evidence}]}


def _write_dataset(folder: Path, *, mode: str, ids: list[str], cases: list[dict],
                   targets: list[dict], mapping: list[dict], labels: dict[str, str],
                   counts: dict[str, int], source: Path) -> None:
    folder.mkdir()
    interactive = mode == "interactive"
    _write_json(folder / "dataset.json", {
        "schema": "ama-dataset", "name": folder.name, "splits": {"all": ids},
    })
    if interactive:
        episode_rows = [{"id": case["hadm_id"], "turns": [{"id": "t1", "evidence": [
            {"id": "hpi", "type": "history", "text": case["hpi"]}]}]}
                        for case in cases]
    else:
        episode_rows = [_full_episode(c["hadm_id"], c, labels) for c in cases]
    _write_jsonl(folder / "episodes.jsonl", episode_rows)
    _write_jsonl(folder / "cases.jsonl", cases)
    _write_json(folder / "lab_mapping.json", mapping)
    if interactive:
        _write_json(folder / "tool_data_files.json", ["cases.jsonl", "lab_mapping.json"])
    _write_jsonl(folder / "targets.jsonl", targets)
    _write_json(folder / "eval.json", {"scorer": "mimic_cdm"})
    instruction = dataset_instructions(interactive)
    (folder / "instructions.txt").write_text(instruction, encoding="utf-8")
    report = {"source": SOURCE_URL, "source_dir": str(source.resolve()), "mode": mode,
              "admissions": len(ids), "source_row_counts": counts,
              "max_case_characters": max((len(json.dumps(c, ensure_ascii=False)) for c in cases), default=0),
              "license": "PhysioNet Credentialed Health Data License 1.5.0"}
    _write_json(folder / "import_report.json", report)
    shutil.copyfile(source / "LICENSE.txt", folder / "LICENSE.txt")
    write_dataset_cards(
        folder, name=folder.name, source=SOURCE_URL,
        license_name="PhysioNet Credentialed Health Data License 1.5.0",
        purpose_en=("HPI-first requested-examination research benchmark." if interactive else
                    "Full-information second-reader research benchmark."),
        purpose_zh=("HPI 起始、按需请求检查的研究基准。" if interactive else "完整病例第二读者研究基准。"),
        construction_en="One episode per admission. Discharge outcomes are evaluator-only targets; all source rows are retained in cases.jsonl, lab_mapping.json and targets.jsonl.",
        construction_zh="每次住院一个 Episode。出院结局仅存于评估目标；所有源数据行保存在 cases.jsonl、lab_mapping.json 和 targets.jsonl。",
        episodes=len(ids), turns=len(ids),
        evidence=(len(ids) if interactive else sum(len(ep["turns"][0]["evidence"]) for ep in episode_rows)),
        scorer="mimic_cdm", targets=len(targets),
        limitations_en="Diagnosis is scored as one of four selected pathologies. Treatment plans are recorded but not automatically scored. The source CSVs do not expose event timestamps; some extracted examination text may reflect later care. Full-information cases may exceed model context limits. Keep derived data and run logs on restricted storage.",
        limitations_zh="诊断按四种已筛选病种评分；治疗计划仅记录，不自动评分。源 CSV 不提供事件时间戳，部分查体文本可能反映后续诊疗。完整病例可能超过模型上下文限制。派生数据和运行日志须保存在受限存储中。",
    )


def dataset_instructions(interactive: bool) -> str:
    return (
        "You are reviewing a de-identified abdominal-pathology case for research evaluation. "
        "Choose the most likely diagnosis from appendicitis, cholecystitis, diverticulitis, "
        "and pancreatitis. This is not a live clinical decision.\n"
        + ("Start with the HPI. Request physical examination and complete laboratory results. "
           "List available imaging reports before reading reports by ID; request microbiology as needed. "
           "The task answer has fields diagnosis (one of the four labels) and treatment_plan "
           "(a concise proposed plan).\n" if interactive else
           "All extracted information is provided together. The task answer has one field, "
           "diagnosis (one of the four labels).\n"))


def import_mimic_cdm(source: Path, out: Path, *, limit: int | None = None,
                     ids: list[str] | None = None) -> dict:
    """Build both self-contained AMA datasets; refuse to overwrite existing outputs."""
    source, out = Path(source), Path(out)
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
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
    if not selected:
        raise ValueError("no admissions selected")
    cases = [{"hadm_id": hadm, "hpi": hpi[hadm], "pe": pe[hadm],
              "labs": grouped["laboratory_tests"].get(hadm, []),
              "microbiology": grouped["microbiology"].get(hadm, []),
              "imaging": grouped["radiology_reports"].get(hadm, [])} for hadm in selected]
    target_rows = [{"id": hadm, "turns": {"t1": {
        "answer": {"diagnosis": labels_by_id[hadm]},
        "discharge_diagnosis": discharge[hadm],
        "discharge_procedures": grouped["discharge_procedures"].get(hadm, []),
        "icd_diagnosis": grouped["icd_diagnosis"].get(hadm, []),
        "icd_procedures": grouped["icd_procedures"].get(hadm, []),
    }}} for hadm in selected]
    counts = {name: len(rows) for name, rows in tables.items()}
    counts["lab_test_mapping"] = len(mapping)
    final_names = ["mimic_cdm_interactive", "mimic_cdm_full_info"]
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in final_names):
        raise FileExistsError("MIMIC-CDM output already exists; choose an empty output parent")
    staging = out / f".mimic_cdm_import_{uuid4().hex}"
    staging.mkdir()
    try:
        for mode, name in (("interactive", final_names[0]), ("full_info", final_names[1])):
            _write_dataset(staging / name, mode=mode, ids=selected, cases=cases,
                           targets=target_rows, mapping=mapping, labels=lab_labels,
                           counts=counts, source=source)
        for name in final_names:
            os.rename(staging / name, out / name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return {"admissions": len(selected), "outputs": [str(out / name) for name in final_names],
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


class MimicCDMScorer(BaseScorer):
    """Keep four-way diagnosis accuracy primary and score diagnosis text separately."""

    name = "mimic_cdm"
    primary_metric = "diagnosis_accuracy"
    supports_judge = True

    def answer_text(self, answer: object) -> str:
        """Extract the diagnosis without exposing the treatment plan to the judge."""
        if isinstance(answer, dict):
            answer = answer.get("diagnosis")
        return super().answer_text(answer)

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
        judge: LLMJudge | None = None, judge_with_image: bool = False,
    ) -> ScorerReport:
        """Use only answer.diagnosis. The targets contain no reference treatment plan."""
        for episode in dataset.episodes:
            target = dataset.targets.get(episode.id)
            gold = target.turns.get("t1", {}).get("answer") if target else None
            if (len(episode.turns) != 1 or episode.turns[0].id != "t1"
                    or not isinstance(gold, dict) or gold.get("diagnosis") not in PATHOLOGIES):
                raise ValueError(f"missing or invalid pathology target: {episode.id}")

        text = score_open_qa.score(dataset, decisions, answer_text=self.answer_text,
                                   judge=judge, judge_with_image=judge_with_image)
        choice = ChoiceEvaluator()
        per_pathology = {label: {"correct": 0, "total": 0} for label in PATHOLOGIES}
        objects = 0
        for eid, row, target, answer in iter_turns(dataset, decisions):
            wanted = target["answer"]["diagnosis"]
            structured = isinstance(answer, dict)
            objects += structured
            pred = self.answer_text(answer).strip().casefold() if row["termination"] == "completed" else ""
            result = choice.evaluate(pred, wanted, options=PATHOLOGIES)
            turn = text.per_episode[eid].turns[0]
            turn.primary_score = result.score
            turn.valid_answer = result.valid_answer
            turn.evaluators[self.primary_metric] = result
            turn.metrics[self.primary_metric] = result.score
            turn.metadata.update(reference_label=wanted, predicted_label=pred or None, answer_is_object=structured)
            per_pathology[wanted]["correct"] += int(result.score)
            per_pathology[wanted]["total"] += 1

        return self._report(text.per_episode, {
            **text.aggregate,
            "answer_object_format": RateMetric(num=objects, den=len(dataset.episodes)),
            "per_pathology": per_pathology,
            "treatment_scored": False,
        })


score_mimic_cdm = MimicCDMScorer()


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Import MIMIC-IV-Ext-CDM into two AMA datasets")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="parent of both processed datasets")
    parser.add_argument("--limit", type=int, help="small deterministic subset for local verification")
    parser.add_argument("--id", action="append", dest="ids", help="select one admission ID")
    args = parser.parse_args(argv)
    report = import_mimic_cdm(args.source, args.out, limit=args.limit, ids=args.ids)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def configure_cli(parser):
    parser.add_argument('--limit', type=int)
    parser.add_argument('--id', action='append', dest='ids')


def import_from_cli(args):
    # Preserve the original two-view source conversion. The reviewed open-answer
    # interactive cohort is a separate explicit preparation step.
    return import_mimic_cdm(args.source, args.out, limit=args.limit, ids=args.ids)
