"""Offline ROCOv2 radiology conversion into single-turn image Episodes."""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import unicodedata
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..data import Dataset
from ..dataset_card import write_dataset_cards
from ..evaluation.base import BaseScorer, Decisions
from ..evaluation.schemas import EpisodeEvaluation, EvaluationResult, RateMetric, ScorerReport, TurnEvaluation
from ..evaluation.turns import expected_rows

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


def _caption_tokens(value: Any) -> list[str]:
    if not isinstance(value, str):
        return []
    return _WORD_RE.findall(unicodedata.normalize("NFKC", value).lower())


def _cui_set(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    return {v.strip().upper() for v in value if isinstance(v, str) and v.strip()}


def _overlap_counts(prediction: object, reference: object) -> Counter[str]:
    pred = prediction if isinstance(prediction, dict) else {}
    gold = reference if isinstance(reference, dict) else {}
    tokens = Counter(_caption_tokens(pred.get("caption")))
    gold_tokens = Counter(_caption_tokens(gold.get("caption")))
    cuis = _cui_set(pred.get("cuis"))
    gold_cuis = _cui_set(gold.get("cuis"))
    return Counter(
        caption_token_overlap=(tokens & gold_tokens).total(),
        caption_token_predicted=tokens.total(),
        caption_token_gold=gold_tokens.total(),
        cui_overlap=len(cuis & gold_cuis),
        cui_predicted=len(cuis),
        cui_gold=len(gold_cuis),
    )


def _rates(counts: Counter[str]) -> dict[str, RateMetric]:
    rates = {}
    for name in ("caption_token", "cui"):
        matched = counts[f"{name}_overlap"]
        predicted = counts[f"{name}_predicted"]
        gold = counts[f"{name}_gold"]
        rates[f"{name}_precision"] = RateMetric(num=matched, den=predicted)
        rates[f"{name}_recall"] = RateMetric(num=matched, den=gold)
        rates[f"{name}_f1"] = RateMetric(num=2 * matched, den=predicted + gold)
    return rates


class ROCOv2Scorer(BaseScorer):
    """Pool caption tokens and distinct CUIs across turns before computing micro F1."""

    name = SCORER
    primary_metric = "caption_token_f1"

    def score(
        self, dataset: Dataset, decisions: Decisions, *, histories: Mapping[str, Any] | None = None,
    ) -> ScorerReport:
        per = {}
        totals: Counter[str] = Counter()
        refs_covered = refs_total = 0
        for episode in dataset.episodes:
            target = dataset.targets.get(episode.id)
            turns = []
            for row in expected_rows(episode, decisions):
                decision = row["decision"] or {}
                reference = target.turns.get(row["turn_id"]) if target else None
                counts = _overlap_counts(decision.get("answer"), (reference or {}).get("answer"))
                rates = _rates(counts) if reference is not None else {}
                primary = EvaluationResult(
                    score=(rates[self.primary_metric].value or 0.0) if rates else 0.0,
                    valid_answer=counts["caption_token_predicted"] > 0,
                )
                turn = TurnEvaluation.from_row(
                    row, self.primary_metric, {self.primary_metric: primary},
                    model_calls=row["model_calls"], usage=row["usage"], duration_ms=row["duration_ms"],
                    scored=reference is not None,
                )
                turns.append(turn)
                if reference is None:
                    continue
                totals.update(counts)
                turn.metrics.update({k: rate.value for k, rate in rates.items()})
                turn.metadata["overlap_counts"] = dict(counts)
                required = set(reference.get("required_evidence") or [])
                if required:
                    covered = required <= set(decision.get("citations") or [])
                    turn.metrics["refs_covered"] = covered
                    refs_covered += int(covered)
                    refs_total += 1
            per[episode.id] = EpisodeEvaluation(turns=turns, metadata={
                "target_present": target is not None,
                "completion": RateMetric(num=sum(t.submitted for t in turns), den=len(turns)),
            })

        aggregate = _rates(totals)
        aggregate["refs_covered"] = RateMetric(num=refs_covered, den=refs_total)
        primary_rate = aggregate.pop(self.primary_metric)
        return self._report(per, aggregate, primary_rate=primary_rate)
