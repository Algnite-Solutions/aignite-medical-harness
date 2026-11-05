"""Offline conversion of the pinned English SLAKE questions into AMA."""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from collections import Counter
from io import BytesIO
from pathlib import Path, PurePosixPath

from ..data import validate_dataset

REPOSITORY = "BoKelvin/SLAKE"
REVISION = "a9083ce6c34ac3ffb17671a605962924d8a8f9e9"
SOURCE_LOCK = Path(__file__).with_name("slake-source.lock.json")
SPLITS = ("train", "validation", "test")
INSTRUCTIONS = (
    "Answer the medical visual question in concise English using the supplied image.\n"
    "The answer field must be a short string, not an object. Give the requested answer "
    "without adding explanations to that field. Use yes or no only when the question asks for it.\n"
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def check_source(source: Path, source_lock: Path) -> dict:
    lock = json.loads(source_lock.read_text(encoding="utf-8"))
    if lock.get("repository") != REPOSITORY or lock.get("revision") != REVISION:
        raise ValueError("invalid pinned SLAKE source identity")
    expected = {"imgs.zip", "train.json", "validation.json", "test.json"}
    if len(lock["files"]) != 4 or {item["path"] for item in lock["files"]} != expected:
        raise ValueError("source lock must contain exactly the four required files")
    for item in lock["files"]:
        path = source / item["path"]
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(f"missing or invalid source file: {item['path']}")
        if digest(path) != item["sha256"]:
            raise ValueError(f"source checksum mismatch: {item['path']}")
    return lock


def import_slake(source: Path, out: Path, *, source_lock: Path = SOURCE_LOCK) -> dict:
    from PIL import Image

    source, out = Path(source), Path(out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    lock = check_source(source, source_lock)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    splits, counts, seen, artifacts, missing_references = {}, {}, set(), {}, []
    try:
        (stage / "artifacts" / "images").mkdir(parents=True)
        with zipfile.ZipFile(source / "imgs.zip") as archive, \
                (stage / "episodes.jsonl").open("w", encoding="utf-8", newline="\n") as eps, \
                (stage / "targets.jsonl").open("w", encoding="utf-8", newline="\n") as gold, \
                (stage / "provenance.jsonl").open("w", encoding="utf-8", newline="\n") as origins:
            members = archive.namelist()
            if len(members) != len(set(members)):
                raise ValueError("duplicate zip member")
            for name in members:
                p = PurePosixPath(name)
                if p.is_absolute() or ".." in p.parts or "\\" in name:
                    raise ValueError(f"unsafe archive member: {name}")
            for split in SPLITS:
                rows = json.loads((source / f"{split}.json").read_text(encoding="utf-8"))
                if not isinstance(rows, list):
                    raise ValueError(f"expected source row array: {split}")
                splits[split], kinds = [], Counter()
                for index, row in enumerate(rows):
                    qid = row.get("qid")
                    if not isinstance(qid, int) or isinstance(qid, bool) or qid < 0 or qid in seen:
                        raise ValueError(f"invalid or duplicate qid: {qid}")
                    seen.add(qid)
                    if row.get("q_lang") != "en":
                        continue
                    question, answer, kind = row.get("question"), row.get("answer"), row.get("answer_type")
                    if kind not in {"OPEN", "CLOSED"} or not isinstance(question, str) or not question.strip() or not isinstance(answer, str):
                        raise ValueError(f"invalid English question: {qid}")
                    relative = row.get("img_name")
                    if not isinstance(relative, str) or not relative or "\\" in relative:
                        raise ValueError(f"invalid image path: {qid}")
                    path = PurePosixPath(relative)
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError(f"unsafe image path: {qid}")
                    member = "imgs/" + relative
                    if member not in members:
                        raise ValueError(f"missing image: {member}")
                    if member not in artifacts:
                        data = archive.read(member)  # Zip CRC is checked by read().
                        with Image.open(BytesIO(data)) as image:
                            image.verify()
                            ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
                        if ext is None:
                            raise ValueError(f"unsupported image: {member}")
                        sha = hashlib.sha256(data).hexdigest()
                        artifact = f"artifacts/images/{sha}{ext}"
                        (stage / artifact).write_bytes(data)
                        artifacts[member] = (artifact, sha)
                    artifact, sha = artifacts[member]
                    eid = f"slake-{split}-{qid:06d}"
                    if not answer.strip():
                        missing_references.append(eid)
                    episode = {"id": eid, "turns": [{"id": "t1", "observation": question,
                        "evidence": [{"id": "image", "type": "image", "file": artifact}]}]}
                    target = {"id": eid, "turns": {"t1": {
                        "answer": answer, "answer_type": kind,
                        "reference_status": "present" if answer.strip() else "missing",
                        **{k: row[k] for k in ("modality", "content_type", "base_type", "location") if k in row}}}}
                    origin = {"id": eid, "repository": REPOSITORY, "revision": REVISION,
                        "split": split, "source_index": index, "qid": qid,
                        "source_image": relative, "image_sha256": sha}
                    for stream, value in ((eps, episode), (gold, target), (origins, origin)):
                        stream.write(json.dumps(value, ensure_ascii=False) + "\n")
                    splits[split].append(eid)
                    kinds[kind] += 1
                if not splits[split]:
                    raise ValueError(f"empty English split: {split}")
                counts[split] = dict(kinds)
        write_json(stage / "dataset.json", {"schema": "ama-dataset", "name": out.name, "splits": splits})
        write_json(stage / "eval.json", {"scorer": "slake_v1"})
        (stage / "instructions.txt").write_text(INSTRUCTIONS, encoding="utf-8", newline="\n")
        report = {"repository": REPOSITORY, "revision": REVISION, "language": "en",
            "split_counts": {s: len(splits[s]) for s in SPLITS}, "answer_types": counts,
            "unique_images": len(set(artifacts.values())), "source_files": lock["files"],
            "missing_reference_ids": missing_references}
        write_json(stage / "import_report.json", report)
        errors = validate_dataset(stage)
        if errors:
            raise ValueError(f"invalid imported dataset: {errors}")
        # rename refuses existing nonempty directories and stays on the same filesystem.
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
        return report
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def configure_cli(parser) -> None:
    pass


def import_from_cli(args) -> dict:
    return import_slake(args.source, args.out)
