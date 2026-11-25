"""Import the pinned PMC-VQA test_clean questions and complete figure bytes offline."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
from argparse import ArgumentParser, Namespace
from collections import Counter
from pathlib import Path

from ..data import validate_dataset
from ..pmc_vqa_score import LABELS, SCORER
from ..recorder import write_json
from ..regression.inputs import canonical, digest, read_json

REPOSITORY = "RadGenome/PMC-VQA"
REVISION = "b56ae594f794867893143b337b4118a835794647"
DEFAULT_LOCK = Path(__file__).resolve().parents[3] / "benchmarks/pmc-vqa/source.lock.json"
ROW_FIELDS = ("Figure_path", "Question", "Answer", *(f"Choice {label}" for label in LABELS), "Answer_label")
INSTRUCTIONS = ('Use the supplied figure to answer the multiple-choice question. '
                'Choose exactly one of A, B, C, D. In your Decision use '
                '{"choice":"A"} as the answer object, replacing A with your chosen label.\n')

# Standalone terminal annotations can be removed without altering the option.
# Prose such as "none of the above options are correct" is ordinary option text.
MARKER = re.compile(r"(?:\(\s*correct(?:\s+answer)?\s*\)|\[\s*correct(?:\s+answer)?\s*\]|[✓✔✅])",
                    re.IGNORECASE)
SOLUTION = re.compile(r"\b(?:(?:correct\s+)?answer(?:_label|\s+label)?\s*[:=]|"
                      r"(?:correct\s+answer|answer)\s+is\s+(?:option\s+)?[A-D]\b|"
                      r"(?:explanation|rationale|(?:figure\s+)?caption)\s*:)", re.IGNORECASE)
FIGURE_NAME = re.compile(r"(PMC\d+)_([\w.-]+)\.(?:jpe?g|png|gif|webp)", re.IGNORECASE)


def configure_cli(parser: ArgumentParser) -> None:
    parser.add_argument("--source-lock", type=Path, default=DEFAULT_LOCK,
                        help="reviewed source.lock.json adjacent to images.sha256 and article-licenses.json")


def import_from_cli(args: Namespace) -> dict:
    return import_pmc_vqa(args.source, args.out, source_lock=args.source_lock)


def _locked_images(source: Path, lock_path: Path) -> tuple[dict, dict[str, str]]:
    lock = read_json(lock_path)["dataset"]
    annotations = lock["annotations"]
    if (lock["repository"] != REPOSITORY or lock["revision"] != REVISION
            or lock["split"] != "test_clean" or annotations["path"] != "test_clean.csv"):
        raise ValueError("unexpected PMC-VQA source identity")
    if digest(source / "test_clean.csv") != annotations["sha256"]:
        raise ValueError("test_clean.csv checksum mismatch")
    spec = lock["images"]
    if spec["manifest"] != "images.sha256":
        raise ValueError("expected images.sha256 in the reviewed lock directory")
    manifest = lock_path.parent / spec["manifest"]
    if digest(manifest) != spec["sha256"]:
        raise ValueError("images.sha256 checksum mismatch")
    hashes = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  images/([^/\\]+)", line)
        if not match or not FIGURE_NAME.fullmatch(match[2]) or match[2] in hashes:
            raise ValueError("invalid or duplicate locked figure name")
        hashes[match[2]] = match[1]
    if not hashes or len(hashes) != spec["count"]:
        raise ValueError("incomplete figure manifest")
    return lock, hashes


def _copy_figure(source: Path, stage: Path, name: str, sha: str) -> str:
    from PIL import Image

    path = source / "images" / name
    if path.is_symlink() or (source / "images").is_symlink():
        raise ValueError(f"unexpected image symlink: {name}")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != sha:
        raise ValueError(f"figure checksum mismatch: {name}")
    with Image.open(io.BytesIO(content)) as image:
        extension = {"JPEG": ".jpg", "PNG": ".png", "GIF": ".gif", "WEBP": ".webp"}.get(image.format)
        if extension is None:
            raise ValueError(f"unsupported image format: {name}")
        image.load()
    # Main's model client derives MIME from the extension. Keep original pixels and container.
    relative = f"artifacts/{sha}{extension}"
    if not (stage / relative).exists():
        (stage / relative).write_bytes(content)
    return relative


def _audited_text(row: dict, eid: str, findings: list) -> tuple[str, str] | None:
    """Audit source fields before projecting them. Any exclusion is recorded by ID."""
    question = row["Question"].strip()
    gold = row["Answer_label"].strip()
    issues = set()
    if not question or gold not in LABELS:
        issues.add(("invalid_question_or_label", "Question/Answer_label"))
    if MARKER.search(question) or SOLUTION.search(question):
        issues.add(("solution_in_question", "Question"))
    choices = {}
    for label in LABELS:
        field = f"Choice {label}"
        text = row[field].strip()
        prefix = re.match(r"^([A-D])\s*:\s*", text)
        if prefix:
            if prefix[1] != label:
                issues.add(("option_prefix_mismatch", field))
            text = text[prefix.end():].strip()
        matches = list(MARKER.finditer(text))
        if matches:
            if label == gold and len(matches) == 1 and matches[0].end() == len(text):
                text = text[:matches[0].start()].strip()
                findings.append({"id": eid, "action": "clean", "reason": "gold_option_terminal_marker", "field": field})
            else:
                issues.add(("ambiguous_option_marker", field))
        if SOLUTION.search(text):
            issues.add(("solution_in_option", field))
        if not text:
            issues.add(("empty_option", field))
        choices[label] = text
    if gold in choices:
        reference = MARKER.sub("", row["Answer"].strip()).strip()
        if not reference or choices[gold] != reference:
            issues.add(("reference_text_mismatch", "Answer"))
        if reference and re.search(r"(?<!\w)" + re.escape(reference) + r"(?!\w)", question, re.IGNORECASE):
            findings.append({"id": eid, "action": "review", "reason": "reference_text_in_question",
                             "field": "Question"})
        normalized = [value.casefold() for value in choices.values()]
        if normalized.count(choices[gold].casefold()) > 1:
            issues.add(("ambiguous_gold_option", "Choice A–D"))
        elif len(set(normalized)) < len(LABELS):
            findings.append({"id": eid, "action": "retain", "reason": "repeated_distractor", "field": "Choice A–D"})
    for reason, field in sorted(issues):
        findings.append({"id": eid, "action": "exclude", "reason": reason, "field": field})
    if issues:
        return None
    return question, "\n".join(f"{label}: {choices[label]}" for label in LABELS)


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def import_pmc_vqa(source: Path, out: Path, *, source_lock: Path = DEFAULT_LOCK) -> dict:
    source, out, source_lock = Path(source), Path(out), Path(source_lock)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output exists: {out}")
    lock, image_hashes = _locked_images(source, source_lock)
    license_path = source_lock.parent / "article-licenses.json"
    if (lock["article_licenses"]["index_path"] != license_path.name or
            digest(license_path) != lock["article_licenses"]["index_sha256"]):
        raise ValueError("article license index checksum mismatch")
    license_index = read_json(license_path)
    if (license_index["source"]["revision"] != REVISION or
            license_index["source"]["sha256"] != lock["article_licenses"]["sha256"] or
            license_index["split_sha256"] != lock["annotations"]["sha256"]):
        raise ValueError("article license index does not match source")
    with (source / "test_clean.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not set(ROW_FIELDS).issubset(fields):
            raise ValueError("missing or repeated CSV column")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError("malformed test_clean CSV record")
    if {row["Figure_path"] for row in rows} != set(image_hashes):
        raise ValueError("CSV figure set differs from source lock")

    episodes, targets, origins, findings = [], [], [], []
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ama-pmc-vqa-", dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        (stage / "artifacts").mkdir(parents=True)
        artifacts = {name: _copy_figure(source, stage, name, sha) for name, sha in image_hashes.items()}
        for index, row in enumerate(rows, 1):
            eid = f"pmc-vqa-test-clean-{index:06d}"
            text = _audited_text(row, eid, findings)
            if text is None:
                continue
            question, options = text
            name = row["Figure_path"]
            pmcid, figure_id = FIGURE_NAME.fullmatch(name).groups()
            article = license_index["articles"].get(pmcid, {})
            episodes.append({"id": eid, "turns": [{"id": "t1", "evidence": [
                {"id": "image", "type": "image", "file": artifacts[name]},
                {"id": "question", "type": "text", "text": question},
                {"id": "options", "type": "text", "text": options},
            ]}]})
            targets.append({"id": eid, "turns": {"t1": {"answer": {"choice": row["Answer_label"].strip()},
                            "reference_text": row["Answer"].strip(), "options": list(LABELS)}}})
            origins.append({"id": eid, "source_split": "test_clean", "source_row": index,
                            "row_sha256": canonical([row[field] for field in ROW_FIELDS]),
                            "source_revision": REVISION, "pmcid": pmcid, "figure_id": figure_id,
                            "figure_path": name, "image_sha256": image_hashes[name],
                            "article_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                            "license": article.get("license"), "citation": article.get("citation"),
                            "pmid": article.get("pmid")})
        count = len(episodes)
        if not count:
            raise ValueError("no eligible questions after text audit")
        skipped = sorted({item["id"] for item in findings if item["action"] == "exclude"})
        excluded_fields = sorted(set(fields) - {"Question", "Figure_path", *(f"Choice {label}" for label in LABELS)})
        text_fields = ["Question", *(f"Choice {label}" for label in LABELS)]
        report = {"source": {"repository": REPOSITORY, "revision": REVISION, "split": "test_clean",
                             "annotations_sha256": lock["annotations"]["sha256"], "source_lock_sha256": digest(source_lock),
                             "image_manifest_sha256": lock["images"]["sha256"], "article_licenses_sha256": digest(license_path)},
                  "source_rows": len(rows), "imported_questions": count, "skipped": skipped,
                  "unique_images": len({origin["image_sha256"] for origin in origins}),
                  "unique_figure_paths": len({origin["figure_path"] for origin in origins}),
                  "unique_articles": len({origin["pmcid"] for origin in origins}),
                  "audit": {"excluded_input_columns": {field: sum(bool(row[field].strip()) for row in rows)
                                                       for field in excluded_fields},
                            "marker_field_hits": {field: sum(bool(MARKER.search(row[field])) for row in rows)
                                                  for field in text_fields},
                            "reason_counts": dict(sorted(Counter(item["reason"] for item in findings).items())),
                            "findings": findings}}
        write_json(stage / "dataset.json", {"schema": "ama-dataset", "name": "pmc-vqa",
                                            "splits": {"test": [episode["id"] for episode in episodes]}})
        for filename, records in [("episodes", episodes), ("targets", targets), ("provenance", origins)]:
            _write_rows(stage / f"{filename}.jsonl", records)
        (stage / "instructions.txt").write_text(INSTRUCTIONS, encoding="utf-8")
        write_json(stage / "eval.json", {"scorer": SCORER})
        write_json(stage / "import_report.json", report)
        errors = validate_dataset(stage)
        if errors:
            raise ValueError("invalid PMC-VQA dataset: " + ", ".join(errors))
        if out.exists() or out.is_symlink():
            raise FileExistsError(f"output exists: {out}")
        stage.rename(out)
    return report
