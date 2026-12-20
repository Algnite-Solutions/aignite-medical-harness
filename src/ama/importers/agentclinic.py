"""Import AgentClinic OpenQA for a single Doctor with deterministic tools.

    python -m ama.importers.agentclinic --variant medqa --source raw --out medqa
    ama run medqa --model dgx-qwen36 --split diagnosis --tools src/ama/importers/agentclinic_tools.py
    ama eval "$RUN" --dimension answer

Set RUN to the resulting run directory. Supply --images-dir for NEJM and use
--split diagnosis to exclude non-diagnosis questions. MIMIC-IV, Spec and Lang require
reconstructed OSCE JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ..data import validate_dataset
from ..dataset_card import write_dataset_cards
from ..recorder import write_json

DEFAULT_SOURCE_FILES = {
    "medqa": "agentclinic_medqa_extended.jsonl",
    "nejm": "agentclinic_nejm_extended.jsonl",
    "mimiciv": "agentclinic_mimiciv_reconstructed.jsonl",
    "spec": "agentclinic_spec_reconstructed.jsonl",
    "lang": "agentclinic_lang_reconstructed.jsonl",
}
RECONSTRUCTED = {"mimiciv", "spec", "lang"}
LANGUAGES = {
    "en": "English", "zh": "Simplified Chinese", "hi": "Hindi", "ko": "Korean",
    "es": "Spanish", "fr": "French", "fa": "Persian",
}
_VARIANT_PROVENANCE = {
    "medqa": (
        "Official AgentClinic release ({name}, https://github.com/SamuelSchmidgall/AgentClinic; MedQA / USMLE vignettes).",
        "MIT License (AgentClinic repository, © 2024 Samuel Schmidgall); derived from MedQA (USMLE).",
    ),
    "nejm": (
        "Official AgentClinic release ({name}, https://github.com/SamuelSchmidgall/AgentClinic; NEJM Image Challenge cases).",
        "MIT License (AgentClinic repository); underlying NEJM Image Challenge text and figures remain subject to NEJM/MMS terms (research use only).",
    ),
    "mimiciv": (
        "Local OSCE reconstruction ({name}) from credentialed MIMIC-IV data (not an official AgentClinic release).",
        "PhysioNet Credentialed Health Data License 1.5.0 (MIMIC-IV v3.1 & MIMIC-IV-Note); restricted, do not redistribute.",
    ),
    "spec": (
        "Local OSCE reconstruction ({name}) from MedMCQA (not an official AgentClinic release).",
        "Apache License 2.0 (openlifescienceai/medmcqa source dataset); local OSCE reconstruction.",
    ),
    "lang": (
        "Local multilingual reconstruction ({name}) from AgentClinic MedQA (not an official AgentClinic release).",
        "MIT License (derived from AgentClinic MedQA); local machine-translated reconstruction.",
    ),
}
TURN_ID = "t1"
DEFAULT_JUDGE_MODEL = "dgx-qwen36-judge"
DIAGNOSIS_QUESTION = "What is the single most likely diagnosis?"
_SENTENCE_SPLIT_RE = re.compile(r'(?<=[.!?])["”’)\]]*\s+')
_MCQ_REWRITES = (
    (re.compile(r"\bToxicity of which of the following\b", re.IGNORECASE), "Toxicity of what substance"),
    (re.compile(r"\bWhich of the following is most likely diagnosis\b"), "What is the most likely diagnosis"),
    (re.compile(r"\bWhich of the following factors is\b"), "What factor is"),
    (re.compile(r"\bWhich of the following is\b"), "What is"),
    (re.compile(r"\bwhich of the following is\b"), "what is"),
    (re.compile(r"\bWhich of the following\b"), "Which"),
    (re.compile(r"\bwhich of the following\b"), "which"),
)
_DIAGNOSIS_QUESTION_RE = re.compile(
    r"^what(?:'s|’s|\s+is)\s+the\s+(?:single\s+)?(?:most\s+)?(?:likely\s+)?diagnosis\?$",
    re.IGNORECASE,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected non-empty string for {field}")
    return value.strip()


def _format_clinical_data(value: Any, indent: int = 0) -> str:
    """Format nested clinical dicts/lists deterministically as readable text."""
    prefix = "  " * indent
    if isinstance(value, dict):
        lines: list[str] = []
        for key, item in value.items():
            label = str(key).replace("_", " ").strip()
            if isinstance(item, dict) and item:
                lines.append(f"{prefix}{label}:")
                lines.append(_format_clinical_data(item, indent + 1))
            elif isinstance(item, list) and item:
                if all(not isinstance(elem, (dict, list)) for elem in item):
                    joined = ", ".join(str(elem).strip() for elem in item if str(elem).strip())
                    lines.append(f"{prefix}{label}: {joined}")
                else:
                    lines.append(f"{prefix}{label}:")
                    lines.append(_format_clinical_data(item, indent + 1))
            else:
                lines.append(f"{prefix}{label}: {_format_clinical_data(item, 0)}")
        return "\n".join(lines)
    if isinstance(value, list):
        lines = []
        for elem in value:
            if isinstance(elem, (dict, list)):
                lines.append(f"{prefix}-")
                lines.append(_format_clinical_data(elem, indent + 1))
            else:
                lines.append(f"{prefix}- {str(elem).strip()}")
        return "\n".join(lines)
    if value is None:
        return "None"
    return str(value).strip()


def _extract_nejm_question(raw_question: str) -> str:
    """Keep the final question without the vignette or multiple-choice wording."""
    last = _SENTENCE_SPLIT_RE.split(" ".join(raw_question.split()))[-1]
    if not last.endswith("?"):
        raise ValueError("missing NEJM question")
    for pattern, repl in _MCQ_REWRITES:
        last = pattern.sub(repl, last)
    return last


def task_instructions(variant: str) -> str:
    if variant != "nejm":
        return (
            "Review this clinical case for research evaluation. Start with the presenting history. "
            "Use list_examinations and get_examination to inspect available physical examination findings, "
            "and list_tests and get_test to inspect available test results as needed before answering. "
            "Catalog calls (list_examinations, list_tests) do not release citeable evidence. "
            "Give one diagnosis in free text. Put only that diagnosis in answer as a JSON string. "
            "Do not include alternatives or a treatment plan.\n"
        )
    else:
        return (
            "Review this clinical case for research evaluation. Start with the presenting history. "
            "Use exam_and_test_findings to inspect examination and test findings, and list_imaging and "
            "request_image to inspect available clinical images as needed before answering. "
            "Catalog calls (list_imaging) do not release citeable evidence. "
            "Give one concise answer to the case question in free text. "
            "Put only that answer in answer as a JSON string. "
            "Do not include alternatives or extra commentary.\n"
        )


def _find_nejm_image(images_dir: Path, case_id: str, image_url: str) -> Path:
    direct = images_dir / f"{case_id}.jpg"
    if direct.is_file():
        return direct
    ids = parse_qs(urlsplit(image_url).query).get("id", [])
    if len(ids) == 1 and re.fullmatch(r"[A-Za-z0-9_-]+", ids[0]):
        source_key = ids[0]
        by_key = images_dir / f"{source_key}.jpg"
        if by_key.is_file():
            return by_key
        matches = sorted(path for path in images_dir.glob(f"*_{source_key}.jpg") if path.is_file())
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError(f"ambiguous NEJM JPEG for {case_id} ({source_key})")
    raise ValueError(f"missing NEJM JPEG for {case_id} in {images_dir}")


def _verify_jpeg(path: Path) -> None:
    with path.open("rb") as stream:
        if stream.read(3) != b"\xff\xd8\xff":
            raise ValueError(f"invalid JPEG signature: {path.name}")


def _osce(row: dict, variant: str) -> tuple[str, str, str, dict]:
    case = row["OSCE_Examination"]
    question = DIAGNOSIS_QUESTION
    if variant == "lang":
        question += f" Answer in {LANGUAGES[row['language']]}."
    history = _format_clinical_data(case["Patient_Actor"])
    answer = _require_text(case["Correct_Diagnosis"], "Correct_Diagnosis")
    tools = {
        "examinations": [
            {"exam_id": f"exam-{i}", "name": key, "findings": value}
            for i, (key, value) in enumerate(case["Physical_Examination_Findings"].items(), 1)
        ],
        "tests": [
            {"test_id": f"test-{i}", "name": key, "results": value}
            for i, (key, value) in enumerate(case["Test_Results"].items(), 1)
        ],
    }
    return question, history, answer, tools


def _image_modalities(row: dict) -> list[str]:
    raw = row.get("type")
    if isinstance(raw, str) and raw.strip():
        return [raw.strip()]
    if isinstance(raw, list):
        items = [str(item).strip() for item in raw if str(item).strip()]
        if items:
            return items
    return ["clinical figure"]


def _nejm(row: dict, case_id: str, images: Path, folder: Path) -> tuple[str, str, str, dict]:
    question = _extract_nejm_question(row["question"])
    history = _require_text(row["patient_info"], "patient_info")
    correct = [option["text"] for option in row["answers"] if option["correct"] is True]
    if len(correct) != 1:
        raise ValueError(f"{case_id} needs exactly one correct answer")
    image = _find_nejm_image(images, case_id, row["image_url"])
    _verify_jpeg(image)
    relative = f"artifacts/{case_id}.jpg"
    shutil.copyfile(image, folder / relative)
    modalities = _image_modalities(row)
    tools = {
        "physical_exams": _require_text(row["physical_exams"], "physical_exams"),
        "images": [{"image_id": "image-1", "file": relative, "modalities": modalities}],
    }
    return question, history, _require_text(correct[0], "answer"), tools


def _sample(ids: list[str], metadata: dict) -> list[str]:
    """Sample up to 50 diagnoses, keeping translations of each Lang case together."""
    rng = random.Random(42)
    if "pair_id" in metadata.get(ids[0], {}):
        pairs = sorted({metadata[key]["pair_id"] for key in ids})
        chosen = set(rng.sample(pairs, min(len(pairs), 50 // len(LANGUAGES))))
        return [key for key in ids if metadata[key]["pair_id"] in chosen]
    return rng.sample(ids, min(50, len(ids)))


def _build_splits(
    targets: list[dict], metadata: dict,
    splits_file: Path | None, source_sha256: str,
) -> dict[str, list[str]]:
    diagnosis, other = [], []
    for target in targets:
        flags = target["turns"][TURN_ID]["review_flags"]
        group = other if "non_diagnosis_question" in flags else diagnosis
        group.append(target["id"])
    splits = {"all": [target["id"] for target in targets]}
    if diagnosis:
        splits.update(diagnosis=diagnosis, sample=_sample(diagnosis, metadata))
    if other:
        splits["non_diagnosis"] = other
    if splits_file is not None:
        # Episode IDs depend on row order. Never reuse reviewed splits across source revisions.
        review = json.loads(splits_file.read_text(encoding="utf-8"))
        if review["source_sha256"] != source_sha256:
            raise ValueError("split file does not match the source SHA-256")
        for name, members in review["splits"].items():
            if name in {"all", "diagnosis", "non_diagnosis", "sample"}:
                raise ValueError(f"cannot replace built-in split {name!r}")
            if not isinstance(members, list) or len(members) != len(set(members)):
                raise ValueError(f"expected unique episode IDs for split {name!r}")
            splits[name] = members
    return splits


def _write_cards(
    folder: Path, variant: str, source: Path, source_sha256: str, count: int,
) -> None:
    source_tpl, license_name = _VARIANT_PROVENANCE[variant]
    source_desc = f"{source_tpl.format(name=source.name)} SHA-256 {source_sha256}"
    if variant in RECONSTRUCTED:
        limitations_en = "Local reconstruction without clinician or native-speaker review; report as reconstructed, not 1:1 with the paper."
        limitations_zh = "本地重建变体，未经临床医生或母语者人工审校，汇报时请标注为 reconstructed，不可直接等同原论文分数。"
        if variant == "mimiciv":
            limitations_en += " Derived from credentialed MIMIC-IV; keep local under PhysioNet DUA."
            limitations_zh += " 源自受控 MIMIC-IV，须在授权本地环境使用。"
    elif variant == "nejm":
        limitations_en = "NEJM source figures remain unsplit; use --split diagnosis to exclude non-diagnosis questions."
        limitations_zh = "NEJM 复合原图当前未拆分；评测诊断能力请使用 --split diagnosis 排除非诊断题。"
    else:
        limitations_en = "Derived from USMLE-style MedQA vignettes rather than longitudinal EHR charts."
        limitations_zh = "源自 USMLE 风格 MedQA 考题，不等同真实住院纵向电子病历。"
    source_license = source.parent / "LICENSE.txt"
    if source_license.is_file():
        shutil.copyfile(source_license, folder / "LICENSE.txt")
    else:
        (folder / "LICENSE.txt").write_text(
            f"Dataset: agentclinic-{variant}-cdm\nSource: {source_desc}\nLicense: {license_name}\n",
            encoding="utf-8",
        )
    write_dataset_cards(
        folder,
        name=f"agentclinic-{variant}-cdm",
        source=source_desc,
        license_name=license_name,
        purpose_en="Single-doctor deterministic-tool clinical OpenQA evaluation under the AMA CDM paradigm.",
        purpose_zh="基于 AMA CDM 范式的单医生确定性工具临床 OpenQA 评测。",
        construction_en=f"Imported from {source.name} with presenting history upfront (1 evidence item/episode) and additional clinical findings/images served via episode-bound deterministic tools.",
        construction_zh=f"从 {source.name} 导入，开局提供现病史（每例 1 条初始证据），其余检查、检验与影像通过病例绑定的确定性工具按需获取。",
        episodes=count,
        turns=count,
        evidence=count,
        scorer="open_qa (rubric)",
        targets=count,
        limitations_en=limitations_en,
        limitations_zh=limitations_zh,
        artifacts_en="Copied NEJM clinical JPEGs under artifacts/ (accessed via list_imaging + request_image)." if variant == "nejm" else None,
        artifacts_zh="复制的 NEJM 临床原图位于 artifacts/（通过 list_imaging + request_image 按需调用）。" if variant == "nejm" else None,
    )


def import_agentclinic(
    variant: str, source: Path, out: Path, *, images_dir: Path | None = None, limit: int | None = None,
    splits_file: Path | None = None,
) -> dict:
    if out.exists():
        raise FileExistsError(out)
    if variant not in DEFAULT_SOURCE_FILES:
        raise ValueError(f"unknown AgentClinic variant: {variant}")
    if source.is_dir():
        source = source / DEFAULT_SOURCE_FILES[variant]
    raw = source.read_bytes()
    source_sha256 = hashlib.sha256(raw).hexdigest()
    lines = [line for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not lines or (limit is not None and limit < 1):
        raise ValueError("select at least one case")

    instructions = task_instructions(variant)
    binding = hashlib.sha256(instructions.encode()).hexdigest()
    episodes, targets, cases = [], [], []
    metadata = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / "dataset"
        folder.mkdir(mode=0o700 if variant == "mimiciv" else 0o755)
        if variant == "nejm":
            (folder / "artifacts").mkdir()
        for index, line in enumerate(lines[:limit], 1):
            row = json.loads(line)
            key = f"agentclinic-{variant}-{index:04d}"
            if variant == "nejm":
                question, history, answer, tools = _nejm(row, key, images_dir or source.parent / "images", folder)
            else:
                question, history, answer, tools = _osce(row, variant)
            evidence = {"id": "hpi", "type": "history", "text": history}
            turn = {"id": TURN_ID, "evidence": [evidence], "observation": question}
            episodes.append({"id": key, "turns": [turn]})
            cases.append({"id": key, "variant": variant, **tools})
            target = {
                "answer": answer, "evaluator": "open_qa", "instructions_sha256": binding, "review_flags": [],
            }
            if variant == "nejm" and not _DIAGNOSIS_QUESTION_RE.fullmatch(question):
                target["review_flags"] = ["non_diagnosis_question"]
            targets.append({"id": key, "turns": {TURN_ID: target}})
            if variant == "lang":
                metadata[key] = {k: row[k] for k in ("id", "language", "pair_id")}
            elif variant == "spec":
                metadata[key] = {k: row[k] for k in ("id", "specialty")}
            elif variant == "nejm":
                metadata[key] = {"image_types": tools["images"][0]["modalities"]}

        splits = _build_splits(targets, metadata, splits_file, source_sha256)
        write_json(folder / "dataset.json", {
            "schema": "ama-dataset", "name": f"agentclinic-{variant}-cdm", "splits": splits,
        })
        _write_jsonl(folder / "episodes.jsonl", episodes)
        _write_jsonl(folder / "cases.jsonl", cases)
        write_json(folder / "tool_data_files.json", ["cases.jsonl"])
        (folder / "instructions.txt").write_text(instructions, encoding="utf-8")
        _write_jsonl(folder / "targets.jsonl", targets)
        write_json(folder / "eval.json", {
            "answer": {"enabled": True, "judge_model": DEFAULT_JUDGE_MODEL, "judge_prompt": "rubric"},
        })
        _write_cards(folder, variant, source, source_sha256, len(episodes))
        report = {
            "variant": variant, "source_file": source.name, "source_sha256": source_sha256,
            "n_imported": len(episodes), "non_diagnosis_count": len(splits.get("non_diagnosis", [])),
            "reconstructed": variant in RECONSTRUCTED,
        }
        write_json(folder / "import_report.json", {**report, "metadata": metadata})
        problems = validate_dataset(folder)
        if problems:
            raise ValueError(f"invalid generated dataset: {problems}")
        folder.rename(out)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Import AgentClinic into AMA OpenQA"
    )
    parser.add_argument("--variant", choices=DEFAULT_SOURCE_FILES, required=True)
    parser.add_argument("--source", type=Path, required=True, help="source JSONL file or directory")
    parser.add_argument("--out", type=Path, required=True, help="new output dataset directory")
    parser.add_argument("--images-dir", type=Path, help="directory containing NEJM clinical JPEGs")
    parser.add_argument("--splits-file", type=Path, help="reviewed splits bound to the source SHA-256")
    parser.add_argument("--limit", type=int, help="import only the first N source cases")
    args = parser.parse_args(argv)
    report = import_agentclinic(
        args.variant,
        args.source,
        args.out,
        images_dir=args.images_dir,
        limit=args.limit,
        splits_file=args.splits_file,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
