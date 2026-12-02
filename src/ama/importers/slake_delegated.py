"""SLAKE with mandatory delegation: a scored answer must follow a sealed research job.

Model-visible files mirror the plain SLAKE import. Targets add counting and
localization references, knowledge questions are marked excluded, and one frozen
cohort of 100 CT and MRI vision questions of the test split selects what is run.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
import random
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from ..data import validate_dataset
from ..slake_delegated_score import (IOU_THRESHOLD, LABEL_ALIASES, MAX_COVERED_TOKENS, NORMALIZATION, SCORER,
                                     iou, normalize_tokens)
from .slake import REPOSITORY, REVISION, SOURCE_LOCK, SPLITS, check_source, write_json

BENCHMARK = "slake-delegated"
COHORT = "test"
SEED = 20261126
COHORT_SIZE = 100
IMAGE_CAP = 3
# X-Ray questions stay out of the cohort: their images carry no pixel-level label map, so a box cannot be confirmed.
MODALITIES = ("CT", "MRI")
# Smallest share of each triggered question type; the rest follows the source proportions.
FLOORS = {"Position-local": 12, "Quantity-count": 12}
POLICY = ("CT and MRI vision questions of the test split; stratified by source content type with a floor of 12 "
          "integer-counting and 12 where-type position questions; questions with a localization reference first, "
          "confirmed references before pending ones; at most 3 questions per image; seeded shuffle; knowledge "
          "questions excluded.")
# Questions whose answers were examined while the protocol was developed. They stay out of the cohort.
EXPOSED_TEST_IDS = (
    "slake-test-011938", "slake-test-011967", "slake-test-011980", "slake-test-012012", "slake-test-012025",
    "slake-test-012079", "slake-test-012093", "slake-test-012282", "slake-test-012295", "slake-test-012328",
    "slake-test-012380", "slake-test-012383", "slake-test-012425", "slake-test-012458", "slake-test-012462",
    "slake-test-012471", "slake-test-012533", "slake-test-012559", "slake-test-012654", "slake-test-012744",
)
ABNORMALITY_LABELS = frozenset({
    "Atelectasis", "Brain Edema", "Brain Enhancing Tumor", "Brain Non-enhancing Tumor", "Cardiomegaly",
    "Effusion", "Infiltrate", "Liver Cancer", "Lung Cancer", "Mass", "Nodule", "Pneumonia", "Pneumothorax"})
ANATOMY_LABELS = frozenset({
    "Bladder", "Brain Stem", "Colon", "Duodenum", "Esophagus", "Heart", "Left Ear", "Left Eye",
    "Left Femoral Head", "Left Kidney", "Left Lung", "Left Mandible", "Left Parotid", "Left Temporal Lobe",
    "Larynx", "Liver", "Rectum", "Right Ear", "Right Eye", "Right Femoral Head", "Right Kidney", "Right Lung",
    "Right Mandible", "Right Parotid", "Right Temporal Lobe", "Small Bowel", "Spleen", "Spinal Cord",
    "Stomach", "Tooth", "Trachea"})
# Words that name a location, size or enhancement but never another organ or finding.
GENERIC_TERMS = frozenset({"left", "right", "upper", "lower", "middle", "lobe", "small", "non", "enhancing"})
GENERIC_ABNORMALITY = frozenset({"abnormality", "lesion", "disease", "problem"})
# Question wording for a label that is not the label's own name.
QUESTION_ALIASES = {
    "brain tumor": ("Brain Enhancing Tumor", "Brain Non-enhancing Tumor"), "ear": ("Left Ear", "Right Ear"),
    "eye": ("Left Eye", "Right Eye"), "femoral head": ("Left Femoral Head", "Right Femoral Head"),
    "kidney": ("Left Kidney", "Right Kidney"), "lung": ("Left Lung", "Right Lung"),
    "mandible": ("Left Mandible", "Right Mandible"), "parotid": ("Left Parotid", "Right Parotid"),
    "pleural effusion": ("Effusion",), "pulmonary infiltration": ("Infiltrate",), "pulmonary nodule": ("Nodule",),
    "temporal lobe": ("Left Temporal Lobe", "Right Temporal Lobe"),
}
INSTRUCTIONS = (
    "Answer the medical visual question in concise English using the supplied image.\n"
    "You are the main agent and must work through the research sub-agent: call research_run exactly once "
    "before the final answer, and base the answer on its sealed findings.\n"
    "You see the whole image but cannot zoom into a region. When a closer look would help, ask the sub-agent "
    "to open the staged image with research_read_image and report what it sees.\n"
    "The result of research_run lists the evidence ID of each claim the sub-agent sealed. Cite those IDs, "
    "and the IDs of claims you record yourself, as the evidence of what you write.\n"
    "The value of answer must be a short phrase, not a sentence or an object, without explanations. "
    "Use yes or no only when the question asks for it, and write counts as numerals.\n"
    "When the question asks where a local organ or finding is, add boxes to the reasoning sentence that "
    "locates it: a list of [left, top, right, bottom] in original image pixels.\n"
)
_WHERE = re.compile(r"^where (?:is/are|is|are|does|do) (?:the )?(.+?)\s*\??$", re.I)
_TAIL = re.compile(r"\s+(?:located|existing|shown|visible)\b.*$|,\s*.*$|\s+(?:in|on|inside|within)\s+(?:this|the)\b.*$", re.I)


def _episode_id(split: str, qid: int) -> str:
    return f"slake-{split}-{qid:06d}"


def _check_members(members: list[str]) -> None:
    if len(members) != len(set(members)):
        raise ValueError("duplicate zip member")
    for name in members:
        part = PurePosixPath(name)
        if part.is_absolute() or ".." in part.parts or "\\" in name:
            raise ValueError(f"unsafe archive member: {name}")


def _load_rows(source: Path) -> list[dict]:
    """Validated English rows of the three splits, each with its AMA episode ID."""
    rows, seen = [], set()
    for split in SPLITS:
        table = json.loads((source / f"{split}.json").read_text(encoding="utf-8"))
        if not isinstance(table, list):
            raise ValueError(f"expected source row array: {split}")
        for index, row in enumerate(table):
            qid = row.get("qid")
            if not isinstance(qid, int) or isinstance(qid, bool) or qid < 0 or qid in seen:
                raise ValueError(f"invalid or duplicate qid: {qid}")
            seen.add(qid)
            if row.get("q_lang") != "en":
                continue
            question, answer, kind = row.get("question"), row.get("answer"), row.get("answer_type")
            if (kind not in {"OPEN", "CLOSED"} or not isinstance(question, str) or not question.strip()
                    or not isinstance(answer, str)):
                raise ValueError(f"invalid English question: {qid}")
            relative = row.get("img_name")
            path = PurePosixPath(relative) if isinstance(relative, str) else None
            if path is None or not relative or "\\" in relative or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"invalid image path: {qid}")
            rows.append({"id": _episode_id(split, qid), "split": split, "qid": qid, "index": index,
                         "question": question, "answer": answer, "answer_type": kind, "img_name": relative,
                         "base_type": row.get("base_type"),
                         **{key: row[key] for key in ("modality", "content_type", "location") if key in row}})
    return rows


class Annotations:
    """Detection boxes and mask regions of one source image, read from the pinned archive."""

    def __init__(self, archive: zipfile.ZipFile):
        self.archive, self.cache = archive, {}

    def get(self, img_name: str) -> tuple | None:
        folder = "imgs/" + img_name.rsplit("/", 1)[0]
        if folder not in self.cache:
            try:
                detection, mask = self.archive.read(folder + "/detection.json"), self.archive.read(folder + "/mask.png")
            except KeyError:
                self.cache[folder] = None
            else:
                self.cache[folder] = (self._boxes(detection), self._regions(mask),
                                      sha256(detection).hexdigest(), sha256(mask).hexdigest())
        return self.cache[folder]

    @staticmethod
    def _boxes(raw: bytes) -> dict[str, list[list[float]]]:
        found = defaultdict(list)
        for entry in json.loads(raw):
            for label, (x, y, width, height) in entry.items():
                found[label].append([float(x), float(y), float(x + width), float(y + height)])
        return dict(found)

    @staticmethod
    def _regions(raw: bytes) -> list[list[int]] | None:
        """Bounding box of each label colour, or None when the mask is not a label map.

        CT and MRI masks hold a few flat label colours. An X-Ray mask is the
        radiograph with its boxes drawn on it, so it cannot confirm a detection box.
        """
        from PIL import Image

        with Image.open(BytesIO(raw)) as image:
            if image.convert("RGB").getcolors(16) is None:
                return None
            mask = image.convert("L")
        return [list(mask.point([255 if i == value else 0 for i in range(256)]).getbbox() or ())
                for _, value in mask.getcolors(256) or [] if value]


def where_target(question: str) -> str | None:
    """The organ or finding a where-question asks about, or None."""
    match = _WHERE.match(question.strip())
    if not match:
        return None
    phrase = _TAIL.sub("", match.group(1)).strip().lower()
    return phrase or None


def _count_gold(answer: str) -> int | None:
    return int(answer) if re.fullmatch(r"\d+", answer.strip()) else None


def stratum(row: dict) -> str:
    """Content type, with the two triggered question types as their own strata."""
    kind = row.get("content_type") or "unspecified"
    if kind == "Position" and where_target(row["question"]) is not None:
        return "Position-local"
    if kind == "Quantity" and _count_gold(row["answer"]) is not None:
        return "Quantity-count"
    return kind


def allocate(total: int, counts: dict[str, int], floors: dict[str, int]) -> dict[str, int]:
    """Shares that meet each floor, then follow the proportions with largest remainders."""
    if not counts:
        return {}
    quotas = dict.fromkeys(counts, 0)
    remaining = total
    for key, floor in floors.items():
        if key in counts:
            quotas[key] = min(floor, counts[key], remaining)
            remaining -= quotas[key]
    exact = {key: remaining * count / sum(counts.values()) for key, count in counts.items()}
    for key, share in exact.items():
        quotas[key] += int(share)
    left = remaining - sum(int(share) for share in exact.values())
    for key in sorted(exact, key=lambda item: (-(exact[item] - int(exact[item])), item))[:left]:
        quotas[key] += 1
    return quotas


def select_cohort(rows: list[dict], size: int, seed: int, exclude=()) -> list[dict]:
    """Seeded stratified selection in source order; unfilled shares spill over."""
    excluded = set(exclude)
    rows = [row for row in rows if row["id"] not in excluded]
    groups = defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    order = random.Random(seed)
    chosen, per_image = [], Counter()

    def take(candidates, limit):
        for row in candidates:
            if not limit:
                return
            if per_image[row["img_name"]] < IMAGE_CAP:
                chosen.append(row)
                per_image[row["img_name"]] += 1
                limit -= 1

    quotas = allocate(min(size, len(rows)), {key: len(items) for key, items in groups.items()}, FLOORS)
    for key in sorted(groups):
        items = sorted(groups[key], key=lambda row: order.random())
        items.sort(key=lambda row: (not row.get("localization"), (row["localization"] or {}).get("status") != "auto"))
        take(items, quotas[key])
    if len(chosen) < size:
        taken = {row["id"] for row in chosen}
        take(sorted((row for row in rows if row["id"] not in taken), key=lambda row: order.random()), size - len(chosen))
    return sorted(chosen, key=lambda row: (SPLITS.index(row["split"]), row["qid"]))


def localization_reference(question: str, annotations: tuple | None, size: tuple[int, int]) -> dict | None:
    """Source detection boxes a where-question's answer must overlap, or None when the source has none."""
    target = where_target(question)
    if target is None or annotations is None:
        return None
    detection, regions, detection_sha, mask_sha = annotations
    key = " ".join(normalize_tokens(target))
    generic = key in GENERIC_ABNORMALITY
    labels = sorted(ABNORMALITY_LABELS) if generic else (
        [label for label in sorted(ANATOMY_LABELS | ABNORMALITY_LABELS) if " ".join(normalize_tokens(label)) == key]
        or list(QUESTION_ALIASES.get(key, ())))
    candidates = {label: detection[label] for label in labels if label in detection}
    if not candidates:
        return None
    boxes = [box for found in candidates.values() for box in found]
    agreement = max((iou(box, region) for box in boxes for region in regions), default=None) if regions else None
    status, reason = "auto", "named source label"
    if generic and len(candidates) > 1:
        status, reason = "pending", "several abnormality labels; choose the acceptable ones"
    elif agreement is not None and agreement < IOU_THRESHOLD:
        status, reason = "pending", "no mask region confirms the detection box"
    return {"image_size": list(size), "target": target, "status": status, "reason": reason,
            "candidates": candidates, "boxes": boxes, "mask_agreement": agreement,
            "mask_check": "unavailable" if agreement is None else "confirmed" if agreement >= IOU_THRESHOLD else "disagrees",
            "annotation": {"detection_sha256": detection_sha, "mask_sha256": mask_sha}}


def _composition(rows: list[dict]) -> dict:
    where = [row for row in rows if stratum(row) == "Position-local"]
    return {"content_type": dict(sorted(Counter(row.get("content_type") or "unspecified" for row in rows).items())),
            "answer_type": dict(sorted(Counter(row["answer_type"] for row in rows).items())),
            "modality": dict(sorted(Counter(row.get("modality") or "unspecified" for row in rows).items())),
            "counting": sum(stratum(row) == "Quantity-count" for row in rows),
            "localization": {"auto": sum((row.get("localization") or {}).get("status") == "auto" for row in where),
                             "pending": sum((row.get("localization") or {}).get("status") == "pending" for row in where),
                             "without_reference": sum(row.get("localization") is None for row in where)}}


def _lock(cohort: str, rows: list[dict], source_lock: dict, exclude: tuple) -> dict:
    public = [{"id": row["id"], "question": row["question"], "image_sha256": row["image_sha256"]} for row in rows]
    return {"schema": "slake-delegated-cohort-v1", "benchmark": BENCHMARK, "cohort": cohort, "scorer": SCORER,
            "repository": REPOSITORY, "revision": REVISION, "source_files": source_lock["files"], "seed": SEED,
            "size": len(rows), "modalities": list(MODALITIES), "image_cap": IMAGE_CAP, "policy": POLICY,
            "excluded_exposed": list(exclude),
            "episode_ids": [row["id"] for row in rows],
            "images": {row["id"]: row["image_sha256"] for row in rows},
            "questions_sha256": sha256(json.dumps(public, ensure_ascii=False, sort_keys=True,
                                                  separators=(",", ":")).encode()).hexdigest(),
            "composition": _composition(rows)}


def write_review(dataset: Path) -> dict:
    """Overlay sheets and a decision list for every cohort question that has a reference."""
    from PIL import Image, ImageDraw

    targets = {}
    for line in (dataset / "targets.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if "localization" in record["turns"]["t1"]:
            targets[record["id"]] = record["turns"]["t1"]
    episodes = {}
    for line in (dataset / "episodes.jsonl").read_text(encoding="utf-8").splitlines():
        episode = json.loads(line)
        if episode["id"] in targets:
            episodes[episode["id"]] = episode["turns"][0]
    items = []
    for cohort in (COHORT,):
        for eid in json.loads((dataset / f"{cohort}.lock.json").read_text(encoding="utf-8"))["episode_ids"]:
            if eid in targets:
                items.append({"id": eid, "cohort": cohort, "question": episodes[eid]["observation"],
                              "answer": targets[eid]["answer"], **targets[eid]["localization"],
                              "image": episodes[eid]["evidence"][0]["file"]})
    sheets = dataset / "review-images"
    sheets.mkdir(exist_ok=True)
    for start in range(0, len(items), 12):
        canvas = Image.new("RGB", (1280, 1020), "white")
        draw = ImageDraw.Draw(canvas)
        for offset, item in enumerate(items[start:start + 12]):
            x, y = (offset % 4) * 320, (offset // 4) * 340
            with Image.open(dataset / item["image"]) as image:
                scale = min(310 / image.width, 270 / image.height)
                canvas.paste(image.convert("RGB").resize((round(image.width * scale), round(image.height * scale))), (x + 5, y))
            for box in item["boxes"]:
                draw.rectangle([x + 5 + box[0] * scale, y + box[1] * scale,
                                x + 5 + box[2] * scale, y + box[3] * scale], outline="lime", width=2)
            text = f"{start + offset + 1}. {item['id']} [{item['status']}] {item['target']} -> {item['answer']}\n{item['question'][:52]}"
            draw.text((x + 5, y + 274), text, fill="black")
        canvas.save(sheets / f"review-{start // 12 + 1}.png")
    review = {"schema": "slake-delegated-localization-review-v1", "count": len(items), "items": items}
    write_json(dataset / "localization-review.json", review)
    return review


def apply_localization_review(dataset: Path, decisions: dict[str, dict], reviewer: str) -> dict:
    """Store reviewed references: `approved` boxes are scored, `rejected` ones are not.

    decisions maps an episode ID to {"status": "approved" | "rejected"} and may name
    the acceptable `labels` as a subset of the candidates.
    """
    if not reviewer.strip():
        raise ValueError("record who reviewed the references")
    lines, reviewed = [], set()
    for line in (dataset / "targets.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        turn = record["turns"]["t1"]
        decision = decisions.get(record["id"])
        if decision is not None and "localization" in turn:
            if decision.get("status") not in {"approved", "rejected"}:
                raise ValueError(f"invalid localization decision: {record['id']}")
            reference = turn["localization"]
            labels = decision.get("labels", sorted(reference["candidates"]))
            if not set(labels) <= set(reference["candidates"]):
                raise ValueError(f"unknown reference label: {record['id']}")
            reference.update(status=decision["status"],
                             candidates={label: reference["candidates"][label] for label in labels},
                             boxes=[box for label in labels for box in reference["candidates"][label]])
            reviewed.add(record["id"])
        lines.append(json.dumps(record, ensure_ascii=False))
    unknown = sorted(set(decisions) - reviewed)
    if unknown:
        raise ValueError(f"episodes without a localization reference: {unknown}")
    (dataset / "targets.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    approval = {"schema": "slake-delegated-localization-approval-v1", "reviewer": reviewer,
                "decisions_sha256": sha256(json.dumps(decisions, sort_keys=True).encode()).hexdigest(),
                "targets_sha256": sha256((dataset / "targets.jsonl").read_bytes()).hexdigest(),
                "episode_ids": sorted(reviewed)}
    write_json(dataset / "localization-approval.json", approval)
    return approval


def import_slake_delegated(source: Path, out: Path, *, source_lock: Path = SOURCE_LOCK,
                           cohort_size: int = COHORT_SIZE) -> dict:
    from PIL import Image

    source, out = Path(source), Path(out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    lock = check_source(source, source_lock)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}-", dir=out.parent))
    try:
        rows = _load_rows(source)
        if any(not any(row["split"] == split for row in rows) for split in SPLITS):
            raise ValueError("empty English split")
        (stage / "artifacts" / "images").mkdir(parents=True)
        with zipfile.ZipFile(source / "imgs.zip") as archive, \
                (stage / "episodes.jsonl").open("w", encoding="utf-8", newline="\n") as eps, \
                (stage / "targets.jsonl").open("w", encoding="utf-8", newline="\n") as gold, \
                (stage / "provenance.jsonl").open("w", encoding="utf-8", newline="\n") as origins:
            members = archive.namelist()
            _check_members(members)
            annotations, artifacts = Annotations(archive), {}
            for row in rows:
                member = "imgs/" + row["img_name"]
                if member not in members:
                    raise ValueError(f"missing image: {member}")
                if member not in artifacts:
                    data = archive.read(member)  # Zip CRC is checked by read().
                    with Image.open(BytesIO(data)) as image:
                        image.load()
                        ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format)
                        if ext is None:
                            raise ValueError(f"unsupported image: {member}")
                        size = image.size
                    sha = sha256(data).hexdigest()
                    artifact = f"artifacts/images/{sha}{ext}"
                    (stage / artifact).write_bytes(data)
                    artifacts[member] = (artifact, sha, size)
                artifact, sha, size = artifacts[member]
                row.update(image_sha256=sha)
                row["localization"] = (localization_reference(row["question"], annotations.get(row["img_name"]), size)
                                       if row["base_type"] == "vqa" and where_target(row["question"]) else None)
                count = _count_gold(row["answer"])
                turn = {"answer": row["answer"], "answer_type": row["answer_type"],
                        "reference_status": "present" if row["answer"].strip() else "missing",
                        **{key: row[key] for key in ("modality", "content_type", "base_type", "location") if key in row}}
                if row["base_type"] != "vqa":
                    turn["excluded"] = "knowledge_question"
                if count is not None:
                    turn["counting"] = {"gold": count}
                if row["localization"]:
                    turn["localization"] = row["localization"]
                episode = {"id": row["id"], "turns": [{"id": "t1", "observation": row["question"],
                                                       "evidence": [{"id": "image", "type": "image", "file": artifact}]}]}
                origin = {"id": row["id"], "repository": REPOSITORY, "revision": REVISION, "split": row["split"],
                          "source_index": row["index"], "qid": row["qid"], "source_image": row["img_name"], "image_sha256": sha}
                for stream, value in ((eps, episode), (gold, {"id": row["id"], "turns": {"t1": turn}}), (origins, origin)):
                    stream.write(json.dumps(value, ensure_ascii=False) + "\n")
        pool = [row for row in rows if row["base_type"] == "vqa" and row["split"] == "test"
                and row.get("modality") in MODALITIES]
        cohort = select_cohort(pool, cohort_size, SEED, EXPOSED_TEST_IDS)
        if len(cohort) != cohort_size:
            raise ValueError("the cohort must reach the cohort size")
        anatomy = sorted({token for label in ANATOMY_LABELS | ABNORMALITY_LABELS for token in normalize_tokens(label)}
                         - GENERIC_TERMS)
        write_json(stage / "dataset.json", {"schema": "ama-dataset", "name": out.name,
                                            "splits": {split: [row["id"] for row in rows if row["split"] == split] for split in SPLITS}})
        write_json(stage / "eval.json", {"scorer": SCORER, "rules": {
            "normalization": NORMALIZATION, "iou_threshold": IOU_THRESHOLD, "max_covered_tokens": MAX_COVERED_TOKENS,
            "aliases": LABEL_ALIASES, "anatomy_terms": anatomy}})
        (stage / "instructions.txt").write_text(INSTRUCTIONS, encoding="utf-8", newline="\n")
        write_json(stage / f"{COHORT}.lock.json", _lock(COHORT, cohort, lock, EXPOSED_TEST_IDS))
        report = {"repository": REPOSITORY, "revision": REVISION, "language": "en", "scorer": SCORER,
                  "episode_count": len(rows), "unique_images": len(artifacts), "source_files": lock["files"],
                  "cohort": _composition(cohort), "localization_review": {"count": write_review(stage)["count"]}}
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
    return import_slake_delegated(args.source, args.out)
