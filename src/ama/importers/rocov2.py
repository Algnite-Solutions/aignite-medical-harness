"""Offline ROCOv2 radiology conversion into single-turn image Episodes."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data import Dataset
from ..dataset_card import write_dataset_cards

SCORER = "rocov2"
_SPLIT_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path, value_field: str, key_field: str = "ID") -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or key_field not in reader.fieldnames or value_field not in reader.fieldnames:
            raise ValueError(f"{path.name}: expected {key_field} and {value_field} columns")
        rows: dict[str, str] = {}
        for row in reader:
            image_id = (row.get(key_field) or "").strip()
            if image_id:
                rows[image_id] = (row.get(value_field) or "").strip()
        return rows


def _licenses(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"ID", "PMCID", "Attribution", "Link"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"{path.name}: expected {sorted(required)} columns")
        return {(r["ID"] or "").strip(): {k: (r[k] or "").strip()
                                               for k in ("PMCID", "Attribution", "Link")}
                for r in reader if (r.get("ID") or "").strip()}


def _cuis(raw: str) -> list[str]:
    return sorted({part.strip().upper() for part in raw.split(";") if part.strip()})


def import_rocov2(source: Path, out: Path, split: str = "test", limit: int | None = None,
                   ids: list[str] | None = None) -> dict[str, Any]:
    source, out = Path(source), Path(out)
    if not _SPLIT_RE.fullmatch(split):
        raise ValueError(f"invalid split: {split!r}")
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    inputs = {
        "captions": source / f"{split}_captions.csv",
        "concepts": source / f"{split}_concepts_manual.csv",
        "licenses": source / "license_information.csv",
        "mapping": source / "cui_mapping.csv",
    }
    image_dir = source / split
    missing = [str(p) for p in [*inputs.values(), image_dir] if not p.exists()]
    if missing:
        raise FileNotFoundError("missing ROCOv2 input: " + ", ".join(missing))

    captions = _rows(inputs["captions"], "Caption")
    concepts = _rows(inputs["concepts"], "CUIs")
    licenses = _licenses(inputs["licenses"])
    mapping = _rows(inputs["mapping"], "Canonical name", key_field="CUI")
    image_paths = {p.stem: p for p in sorted(image_dir.glob("*.jpg"))}
    complete = sorted(set(captions) & set(concepts) & set(licenses) & set(image_paths))
    if ids is not None:
        selected = []
        for image_id in dict.fromkeys(ids):
            absent = [name for name, rows in (("caption", captions), ("concepts", concepts),
                                                ("license", licenses), ("image", image_paths))
                      if image_id not in rows]
            if absent:
                raise ValueError(f"{image_id}: missing {', '.join(absent)}")
            selected.append(image_id)
    else:
        selected = complete
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("no complete ROCOv2 records selected")

    out.mkdir(parents=True, exist_ok=True)
    artifacts = out / "artifacts"
    artifacts.mkdir(exist_ok=True)
    episodes, targets = [], []
    provenance = []
    for image_id in selected:
        cuis = _cuis(concepts[image_id])
        unknown = [cui for cui in cuis if cui not in mapping]
        if unknown:
            raise ValueError(f"{image_id}: CUI missing from mapping: {unknown}")
        destination = artifacts / image_paths[image_id].name
        shutil.copy2(image_paths[image_id], destination)
        evidence_id = f"image-{image_id}"
        license_row = licenses[image_id]
        provenance.append({"image_id": image_id, **license_row})
        episodes.append({
            "id": image_id,
            "turns": [{
                "id": "t1",
                "evidence": [{"id": evidence_id, "type": "image",
                              "file": f"artifacts/{destination.name}"}],
            }],
        })
        targets.append({"id": image_id, "turns": {"t1": {
            "answer": {"caption": captions[image_id], "cuis": cuis},
            "required_evidence": [evidence_id],
        }}})

    # 直接写入最终格式，不再经过另一套中间字段转换。
    (out / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": out.name, "splits": {split: selected},
    }, indent=2), encoding="utf-8")
    for filename, records in (("episodes.jsonl", episodes), ("targets.jsonl", targets),
                              ("provenance.jsonl", provenance)):
        (out / filename).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                            for row in records), encoding="utf-8")
    (out / "eval.json").write_text('{"scorer": "rocov2"}\n', encoding="utf-8")
    (out / "instructions.txt").write_text(
        "Describe each radiology image in concise English and identify its UMLS concepts.\n"
        "The task answer has fields caption (a description) and cuis (a list of UMLS CUI strings).\n",
        encoding="utf-8")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_dir": str(source.resolve()), "split": split, "selected_ids": selected,
        "n_complete_source_records": len(complete), "n_imported": len(selected),
        "excluded": {"missing_caption": len(set(image_paths) - set(captions)),
                     "missing_concepts": len(set(image_paths) - set(concepts)),
                     "missing_license": len(set(image_paths) - set(licenses))},
        "source_sha256": {name: _sha(path) for name, path in inputs.items()},
        "provenance": provenance,
    }
    (out / "import_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_dataset_cards(
        out, name=out.name,
        source="ROCOv2 radiology (https://github.com/sctg-development/ROCOv2-radiology)",
        license_name="ROCOv2: CC BY-NC-SA 4.0; each image retains its source attribution",
        purpose_en="Single-turn radiology image captioning and UMLS concept prediction research.",
        purpose_zh="用于单轮放射影像描述与 UMLS 概念预测研究。",
        construction_en="Each selected image becomes one Episode with one Turn and one image Evidence item. Captions and CUIs remain evaluator-only targets.",
        construction_zh="每张选定图像转换为一个 Episode、一个 Turn 和一条图像 Evidence；caption 与 CUI 仅保存在 evaluator target 中。",
        episodes=len(episodes), turns=len(episodes), evidence=len(episodes),
        scorer="rocov2", targets=len(targets),
        limitations_en="This derived subset is not an official ROCOv2 benchmark result. Captions have one reference and token overlap does not measure clinical correctness.",
        limitations_zh="该派生子集的结果不是官方 ROCOv2 benchmark 成绩；caption 仅有单一参考，token 重合度不能代表临床正确性。",
        artifacts_en="JPEG images are copied under artifacts/. Per-image PMC links and attributions are recorded in provenance.jsonl and import_report.json.",
        artifacts_zh="JPEG 图像复制到 artifacts/；逐图 PMC 链接与署名记录在 provenance.jsonl 和 import_report.json 中。",
    )
    if len(provenance) <= 20:
        en_rows = ["", "## Included-image provenance", "", "| Image | PMCID | Attribution | Source |",
                   "|---|---|---|---|"]
        zh_rows = ["", "## 收录图像来源", "", "| 图像 | PMCID | 署名 | 来源 |",
                   "|---|---|---|---|"]
        for row in provenance:
            values = (row["image_id"], row["PMCID"], row["Attribution"], row["Link"])
            line = f"| {values[0]} | {values[1]} | {values[2]} | [article]({values[3]}) |"
            en_rows.append(line)
            zh_rows.append(line.replace("[article]", "[论文]"))
        with (out / "DATASET_CARD.md").open("a", encoding="utf-8") as fh:
            fh.write("\n".join(en_rows) + "\n")
        with (out / "DATASET_CARD.zh-CN.md").open("a", encoding="utf-8") as fh:
            fh.write("\n".join(zh_rows) + "\n")
    return report


def _base_turn_entry(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "turn_id": row["turn_id"],
        "submitted": row["decision"] is not None,
        "turn_termination": row["termination"],
        "model_calls": row["model_calls"],
        "usage": row["usage"],
        "duration_ms": row["duration_ms"],
    }


def _caption_tokens(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    return _WORD_RE.findall(unicodedata.normalize("NFKC", value).lower())


def _cui_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {v.strip().upper() for v in value if isinstance(v, str) and v.strip()}


def score_rocov2(dataset: Dataset, decisions: dict[str, list[dict[str, Any]]], *, histories=None) -> dict[str, Any]:
    """Score normalized caption token overlap and unordered UMLS CUI overlap."""
    from ..scorer import _rate, expected_rows

    def _prf(overlap: int, predicted: int, gold: int) -> dict[str, dict[str, Any]]:
        return {
            "precision": _rate(overlap, predicted),
            "recall": _rate(overlap, gold),
            "f1": _rate(2 * overlap, predicted + gold),
        }

    per_episode: dict[str, Any] = {}
    totals = {"caption_overlap": 0, "caption_predicted": 0, "caption_gold": 0,
              "cui_overlap": 0, "cui_predicted": 0, "cui_gold": 0,
              "refs_covered": 0, "refs_total": 0}
    for ep in dataset.episodes:
        rows = expected_rows(ep, decisions)
        target = dataset.targets.get(ep.id)
        turns_out: list[dict[str, Any]] = []
        for row in rows:
            entry = _base_turn_entry(row)
            t = target.turns.get(row["turn_id"]) if target else None
            if t is None:
                entry["scored"] = False
                turns_out.append(entry)
                continue
            decision = row.get("decision") or {}
            state = decision.get("answer") if isinstance(decision.get("answer"), dict) else {}
            want = t.get("answer") if isinstance(t.get("answer"), dict) else {}
            predicted_tokens = Counter(_caption_tokens(state.get("caption")))
            gold_tokens = Counter(_caption_tokens(want.get("caption")))
            caption_overlap = sum((predicted_tokens & gold_tokens).values())
            predicted_cuis = _cui_set(state.get("cuis"))
            gold_cuis = _cui_set(want.get("cuis"))
            cui_overlap = len(predicted_cuis & gold_cuis)
            caption = _prf(caption_overlap, sum(predicted_tokens.values()), sum(gold_tokens.values()))
            cui = _prf(cui_overlap, len(predicted_cuis), len(gold_cuis))
            entry.update({
                "caption_token_precision": caption["precision"],
                "caption_token_recall": caption["recall"],
                "caption_token_f1": caption["f1"],
                "cui_precision": cui["precision"],
                "cui_recall": cui["recall"],
                "cui_f1": cui["f1"],
            })
            required = set(t.get("required_evidence") or [])
            if required:
                entry["refs_covered"] = required <= set(decision.get("citations") or [])
                totals["refs_covered"] += int(entry["refs_covered"])
                totals["refs_total"] += 1
            totals["caption_overlap"] += caption_overlap
            totals["caption_predicted"] += sum(predicted_tokens.values())
            totals["caption_gold"] += sum(gold_tokens.values())
            totals["cui_overlap"] += cui_overlap
            totals["cui_predicted"] += len(predicted_cuis)
            totals["cui_gold"] += len(gold_cuis)
            entry["scored"] = True
            turns_out.append(entry)
        per_episode[ep.id] = {
            "turns": turns_out,
            "target_present": target is not None,
            "completion": _rate(sum(1 for r in rows if r.get("decision")), len(rows)),
        }
    caption = _prf(totals["caption_overlap"], totals["caption_predicted"], totals["caption_gold"])
    cui = _prf(totals["cui_overlap"], totals["cui_predicted"], totals["cui_gold"])
    return {"scorer": SCORER, "per_episode": per_episode, "aggregate": {
        "caption_token_precision": caption["precision"],
        "caption_token_recall": caption["recall"],
        "caption_token_f1": caption["f1"],
        "cui_precision": cui["precision"],
        "cui_recall": cui["recall"],
        "cui_f1": cui["f1"],
        "refs_covered": _rate(totals["refs_covered"], totals["refs_total"]),
    }}
