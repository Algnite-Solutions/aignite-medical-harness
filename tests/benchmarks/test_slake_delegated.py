from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import zipfile

from PIL import Image
import pytest

from ama.catalog import REGISTRY
from ama.cli import _eval_run
from ama.data import load_dataset
from ama.importers import slake_delegated as delegated
from ama.importers.slake import REPOSITORY, REVISION
from ama.runner import execute
from ama.scorer import REGISTRY as SCORERS
from ama.slake_delegated_score import (
    DEFAULT_RULES, answer_tier, delegation, localize, normalize_tokens, parse_boxes, parse_count,
    score_slake_delegated)
from tests.support.dataset_contracts import slake_delegated as built_dataset
from tests.support.fakes import FakeModel, decision

RULES = {**DEFAULT_RULES, "anatomy_terms": ["liver", "lung", "kidney", "nodule", "mass", "frontal"]}
SEALED = json.dumps({"evidence_id": "research:job:digest", "result": {}}) + "\nCiteable evidence IDs: []"
FAILED = json.dumps({"status": "error", "error": "RuntimeError", "text": "no evidence"})


def row(qid, image, question, answer, kind, **extra):
    return {"qid": qid, "image": image, "question": question, "answer": answer, "content_type": kind,
            "modality": "CT", **extra}


def raw_source(root, splits, annotations=None):
    """A source in the shape of the pinned SLAKE release; every image is a 4x4 PNG."""
    annotations = annotations or {}
    raw = root / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "imgs.zip", "w") as archive:
        for folder in sorted({item["image"] for items in splits.values() for item in items}):
            buffer = BytesIO()
            Image.new("RGB", (4, 4), "grey").save(buffer, format="PNG")
            archive.writestr(f"imgs/{folder}/source.jpg", buffer.getvalue())
            if folder not in annotations:
                continue
            labels = annotations[folder]
            archive.writestr(f"imgs/{folder}/detection.json", json.dumps([labels]))
            mask = Image.new("L", (4, 4), 0)
            for value, (x, y, width, height) in zip((100, 200, 300), labels.values()):
                for column in range(x, x + width):
                    for index in range(y, y + height):
                        mask.putpixel((column, index), value)
            buffer = BytesIO()
            mask.save(buffer, format="PNG")
            archive.writestr(f"imgs/{folder}/mask.png", buffer.getvalue())
    for split, items in splits.items():
        rows = [{**item, "q_lang": "en", "answer_type": item.get("answer_type", "OPEN"),
                 "base_type": item.get("base_type", "vqa"), "img_name": f"{item['image']}/source.jpg"} for item in items]
        (raw / f"{split}.json").write_text(json.dumps(rows), encoding="utf-8")
    files = [{"path": name, "size": (raw / name).stat().st_size, "sha256": sha256((raw / name).read_bytes()).hexdigest()}
             for name in ("imgs.zip", "train.json", "validation.json", "test.json")]
    lock = raw / "source.lock.json"
    lock.write_text(json.dumps({"repository": REPOSITORY, "revision": REVISION, "files": files}), encoding="utf-8")
    return raw, lock


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def targets_of(folder):
    return {record["id"]: record["turns"]["t1"] for record in lines(folder / "targets.jsonl")}


def research(result):
    call = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "research_run", "arguments": "{}"}}]}
    return [call, {"role": "tool", "tool_call_id": "c1", "content": result}]


def test_catalog_and_scorer_registry_name_the_same_benchmark():
    spec = REGISTRY["slake-delegated"]
    assert spec.scorer in SCORERS and spec.importer == "slake_delegated"
    assert callable(delegated.configure_cli) and callable(delegated.import_from_cli)


def test_import_writes_one_cohort_with_references(tmp_path, monkeypatch):
    source, _, _ = built_dataset(tmp_path, monkeypatch)
    dataset = load_dataset(source, with_targets=True)
    assert dataset.eval_config.scorer == "slake_delegated_v1"
    assert set(dataset.eval_config.rules) == {"normalization", "iou_threshold", "max_covered_tokens", "aliases", "anatomy_terms"}
    assert "kidney" in dataset.eval_config.rules["anatomy_terms"] and "lobe" not in dataset.eval_config.rules["anatomy_terms"]
    instructions = (source / "instructions.txt").read_text(encoding="utf-8")
    assert "call research_run exactly once" in instructions and "evidence ID of each claim" in instructions
    assert "boxes" in instructions and "targets" not in instructions and "Localization" not in instructions
    test = json.loads((source / "test.lock.json").read_text(encoding="utf-8"))
    assert test["size"] == 100 and test["seed"] == delegated.SEED and test["modalities"] == ["CT", "MRI"]
    assert set(test["episode_ids"]) <= set(dataset.info.splits["test"])
    assert test["excluded_exposed"] == list(delegated.EXPOSED_TEST_IDS)
    assert test["composition"]["counting"] == 33
    assert test["composition"]["localization"] == {"auto": 34, "pending": 0, "without_reference": 0}
    images = {record["id"]: record["source_image"] for record in lines(source / "provenance.jsonl")}
    assert max(Counter(images[eid] for eid in test["episode_ids"]).values()) <= delegated.IMAGE_CAP
    targets = targets_of(source)
    where = next(eid for eid in test["episode_ids"] if targets[eid]["content_type"] == "Position")
    assert targets[where]["localization"]["status"] == "auto"
    assert targets[where]["localization"]["boxes"] == [[1.0, 1.0, 3.0, 3.0]]
    assert targets[where]["localization"]["image_size"] == [4, 4]
    assert all(targets[eid]["counting"] == {"gold": 2} for eid in test["episode_ids"] if "counting" in targets[eid])
    assert all("excluded" not in turn for turn in targets.values())
    review = json.loads((source / "localization-review.json").read_text(encoding="utf-8"))
    assert review["count"] == 34 and len(list((source / "review-images").iterdir())) == 3
    # Importing the same source again is byte-identical.
    rebuilt = tmp_path / "rebuilt"
    delegated.import_slake_delegated(tmp_path / "raw", rebuilt, source_lock=tmp_path / "raw" / "source.lock.json")
    assert not (source / "calibration.lock.json").exists()
    for name in ("test.lock.json", "eval.json", "instructions.txt", "episodes.jsonl", "targets.jsonl",
                 "localization-review.json"):
        assert (source / name).read_bytes() == (rebuilt / name).read_bytes()
    with pytest.raises(FileExistsError):
        delegated.import_slake_delegated(tmp_path / "raw", source, source_lock=tmp_path / "raw" / "source.lock.json")


def test_knowledge_questions_are_excluded_and_never_selected(tmp_path):
    raw, lock = raw_source(tmp_path, {
        "train": [row(1, "a", "Where is the liver?", "Left", "Position"),
                  row(2, "b", "How many organs are there in this image?", "2", "Quantity")],
        "validation": [row(3, "c", "What modality is used to take this image?", "CT", "Modality")],
        "test": [row(4, "d", "Where is the liver?", "Left", "Position"),
                 row(5, "d", "Which organ is this?", "Lung", "KG", base_type="kvqa"),
                 row(6, "e", "What modality is used to take this image?", "CT", "Modality"),
                 row(7, "e", "What modality is used to take this image?", "X-ray", "Modality", modality="X-Ray")]})
    out = tmp_path / "data"
    delegated.import_slake_delegated(raw, out, source_lock=lock, cohort_size=2)
    targets = targets_of(out)
    assert targets["slake-test-000005"]["excluded"] == "knowledge_question"
    assert targets["slake-train-000002"]["counting"] == {"gold": 2}
    # Unannotated images give their where-questions no reference.
    assert "localization" not in targets["slake-test-000004"] and "localization" not in targets["slake-train-000001"]
    test = json.loads((out / "test.lock.json").read_text(encoding="utf-8"))
    # Knowledge questions and X-Ray questions both stay out of the cohort.
    assert len(test["episode_ids"]) == 2 and not {"slake-test-000005", "slake-test-000007"} & set(test["episode_ids"])


def test_import_requires_the_pinned_source_and_full_splits(tmp_path):
    raw, lock = raw_source(tmp_path, {"train": [row(1, "a", "What modality is used to take this image?", "CT", "Modality")],
                                      "validation": [row(2, "a", "What modality is used to take this image?", "CT", "Modality")],
                                      "test": []})
    value = json.loads(lock.read_text(encoding="utf-8"))
    value["files"][0]["sha256"] = "0" * 64
    lock.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="source checksum mismatch"):
        delegated.import_slake_delegated(raw, tmp_path / "data", source_lock=lock)
    files = [{"path": name, "size": (raw / name).stat().st_size, "sha256": sha256((raw / name).read_bytes()).hexdigest()}
             for name in ("imgs.zip", "train.json", "validation.json", "test.json")]
    lock.write_text(json.dumps({"repository": REPOSITORY, "revision": REVISION, "files": files}), encoding="utf-8")
    with pytest.raises(ValueError, match="empty English split"):
        delegated.import_slake_delegated(raw, tmp_path / "data", source_lock=lock)
    assert not (tmp_path / "data").exists() and not list(tmp_path.glob(".data-*"))


@pytest.mark.parametrize("question,target", [
    ("Where is the liver?", "liver"), ("Where is the abnormality in this image?", "abnormality"),
    ("Where is the pneumonia in the lung?", "pneumonia"), ("Where is rectum in this image?", "rectum"),
    ("Where is the pulmonary nodule located in this image?", "pulmonary nodule"),
    ("Where is the heart in this image,left,top or upper left?", "heart"),
    ("Where are the abnormalities in this image?", "abnormalities"),
    ("Where is the brain non-enhancing tumor?", "brain non-enhancing tumor"), ("Where does it hurt?", "it hurt"),
    ("What is the largest organ in the picture?", None)])
def test_where_target(question, target):
    assert delegated.where_target(question) == target


def _annotations(detection, regions):
    return detection, regions, "detection", "mask"


def test_mask_regions_need_a_label_map():
    buffer = BytesIO()
    Image.new("RGB", (4, 4), "black").save(buffer, format="PNG")
    assert delegated.Annotations._regions(buffer.getvalue()) == []
    # Hundreds of colours, as in every X-Ray mask: no regions can be derived.
    gradient = Image.new("RGB", (16, 16))
    gradient.putdata([(red, green, blue) for red in range(4) for green in range(4) for blue in range(16)])
    buffer = BytesIO()
    gradient.save(buffer, format="PNG")
    assert delegated.Annotations._regions(buffer.getvalue()) is None
    mask = Image.new("L", (4, 4), 0)
    mask.putpixel((1, 1), 100)
    mask.putpixel((2, 2), 200)
    buffer = BytesIO()
    mask.save(buffer, format="PNG")
    assert delegated.Annotations._regions(buffer.getvalue()) == [[1, 1, 2, 2], [2, 2, 3, 3]]


def test_localization_reference_rules():
    liver, nodule = [[1.0, 1.0, 3.0, 3.0]], [[0.0, 0.0, 1.0, 1.0]]
    regions = [liver[0], nodule[0]]
    named = delegated.localization_reference("Where is the liver?", _annotations({"Liver": liver}, regions), (4, 4))
    assert named["status"] == "auto" and named["boxes"] == liver and named["mask_agreement"] == 1.0
    paired = delegated.localization_reference("Where is the kidney?", _annotations(
        {"Left Kidney": nodule, "Right Kidney": liver}, regions), (4, 4))
    assert paired["status"] == "auto" and sorted(paired["candidates"]) == ["Left Kidney", "Right Kidney"]
    single = delegated.localization_reference("Where is the abnormality in this image?", _annotations(
        {"Atelectasis": nodule, "Liver": liver}, regions), (4, 4))
    assert single["status"] == "auto" and list(single["candidates"]) == ["Atelectasis"]
    several = delegated.localization_reference("Where is the abnormality in this image?", _annotations(
        {"Atelectasis": nodule, "Nodule": liver}, regions), (4, 4))
    assert several["status"] == "pending" and "several abnormality labels" in several["reason"]
    # A label map that misses the box leaves the reference pending; no label map leaves it automatic.
    disagree = delegated.localization_reference("Where is the liver?", _annotations({"Liver": liver}, [[0, 0, 1, 1]]), (4, 4))
    assert disagree["status"] == "pending" and disagree["mask_check"] == "disagrees"
    unconfirmed = delegated.localization_reference("Where is the liver?", _annotations({"Liver": liver}, []), (4, 4))
    assert unconfirmed["status"] == "auto" and unconfirmed["mask_check"] == "unavailable"
    assert unconfirmed["mask_agreement"] is None and named["mask_check"] == "confirmed"
    assert delegated.localization_reference("Where is the heart?", _annotations({"Effusion": liver}, regions), (4, 4)) is None
    assert delegated.localization_reference("Where is the pain?", _annotations({"Liver": liver}, regions), (4, 4)) is None
    assert delegated.localization_reference("Where is the liver?", None, (4, 4)) is None
    assert delegated.localization_reference("What is in the image?", _annotations({"Liver": liver}, regions), (4, 4)) is None


def test_allocate_meets_floors_then_follows_proportions():
    quotas = delegated.allocate(100, {"Organ": 253, "Position-local": 60, "Quantity-count": 52, "Color": 34}, delegated.FLOORS)
    assert sum(quotas.values()) == 100
    assert quotas == {"Organ": 48, "Position-local": 23, "Quantity-count": 22, "Color": 7}
    assert delegated.allocate(5, {"Organ": 1, "Position-local": 2}, delegated.FLOORS) == {"Organ": 1, "Position-local": 4}
    assert delegated.allocate(100, {}, delegated.FLOORS) == {}


def test_select_cohort_is_seeded_capped_and_skips_exposed():
    kinds = ["Organ", "Position", "Quantity", "Modality", "Color"]
    rows = [{**row(index, f"img{index % 5}", f"Synthetic question {index}?",
                   "2" if kinds[index % 5] == "Quantity" else "CT", kinds[index % 5]),
             "id": f"e{index:03d}", "split": "train", "img_name": f"img{index % 5}", "localization": None}
            for index in range(30)]
    excluded = ("e000", "e001")
    first = delegated.select_cohort(rows, 15, delegated.SEED, exclude=excluded)
    again = delegated.select_cohort(rows, 15, delegated.SEED, exclude=excluded)
    other = delegated.select_cohort(rows, 15, delegated.SEED + 1, exclude=excluded)
    assert [item["id"] for item in first] == [item["id"] for item in again]
    assert len(first) == 15 and not set(excluded) & {item["id"] for item in first}
    assert [item["id"] for item in other] != [item["id"] for item in first]
    assert max(Counter(item["img_name"] for item in first).values()) <= delegated.IMAGE_CAP
    assert [item["id"] for item in first] == sorted(item["id"] for item in first)
    # A where-question with a reference is filled before one without.
    for index in (7, 8):
        rows[index].update(question="Where is the liver?", content_type="Position")
    rows[8]["localization"] = {"status": "auto"}
    chosen = [item["id"] for item in delegated.select_cohort(rows, 15, delegated.SEED, exclude=excluded)]
    assert "e008" in chosen and len(chosen) == 15


def test_apply_localization_review_keeps_only_approved_boxes(tmp_path):
    raw, lock = raw_source(tmp_path, {
        "train": [row(1, "b", "What modality is used to take this image?", "CT", "Modality")],
        "validation": [row(3, "c", "What modality is used to take this image?", "CT", "Modality")],
        "test": [row(2, "a", "Where is the abnormality in this image?", "Top", "Position")]},
        {"a": {"Atelectasis": [1, 0, 1, 1], "Nodule": [0, 0, 1, 1], "Mass": [2, 2, 2, 2]}})
    out = tmp_path / "data"
    delegated.import_slake_delegated(raw, out, source_lock=lock, cohort_size=1)
    reference = targets_of(out)["slake-test-000002"]["localization"]
    assert reference["status"] == "pending" and len(reference["boxes"]) == 3
    decisions = {"slake-test-000002": {"status": "approved", "labels": ["Nodule"]}}
    approval = delegated.apply_localization_review(out, decisions, "reviewer")
    approved = targets_of(out)["slake-test-000002"]["localization"]
    assert approved["status"] == "approved" and approved["boxes"] == [[0.0, 0.0, 1.0, 1.0]]
    assert approval["episode_ids"] == ["slake-test-000002"] and approval["reviewer"] == "reviewer"
    delegated.apply_localization_review(out, {"slake-test-000002": {"status": "rejected"}}, "reviewer")
    assert targets_of(out)["slake-test-000002"]["localization"]["status"] == "rejected"
    with pytest.raises(ValueError, match="unknown reference label"):
        delegated.apply_localization_review(out, {"slake-test-000002": {"status": "approved", "labels": ["Liver"]}}, "reviewer")
    with pytest.raises(ValueError, match="without a localization reference"):
        delegated.apply_localization_review(out, {"slake-train-000001": {"status": "approved"}}, "reviewer")
    with pytest.raises(ValueError, match="record who reviewed"):
        delegated.apply_localization_review(out, {}, "  ")


@pytest.mark.parametrize("reference,prediction,kind,expected", [
    ("Lung", "Lungs", "OPEN", "normalized"), ("1", "One", "OPEN", "normalized"), ("21", "twenty one", "OPEN", "normalized"),
    ("X-Ray", "X-ray", "OPEN", "exact"), ("Yes.", "yes", "CLOSED", "exact"), ("CT", "ct", "OPEN", "exact"),
    ("Mandible", "Lower jaw", "OPEN", "normalized"),
    ("Upper Right Lung", "Right upper lung lobe", "OPEN", "reference_covered"),
    ("Lung", "left and right lung", "OPEN", "reference_covered"), ("Lung", "yes lung", "OPEN", "reference_covered"),
    ("Upper Right Lung", "Right upper lung lobe", "CLOSED", "mismatch"),
    ("Upper Left Lobe", "Left frontal lobe near the midline.", "OPEN", "residual"),
    ("Right Lung", "Right upper lobe", "OPEN", "residual"), ("Breathe", "The lungs bring oxygen into the blood.", "OPEN", "residual"),
    ("Liver", "No liver", "OPEN", "residual"), ("Liver", "No liver", "CLOSED", "mismatch"),
    ("Liver", "Lung and liver", "OPEN", "residual"), ("Liver", "liver " + "large " * 10, "OPEN", "residual"),
    ("Yes", "No", "OPEN", "mismatch"), ("Yes", "Yes, there is", "OPEN", "mismatch"), ("No", "No.", "CLOSED", "exact"),
    ("4", "3", "OPEN", "mismatch"), ("", "CT", "OPEN", "mismatch"), ("CT", None, "OPEN", "invalid"),
    ("CT", "  ", "OPEN", "invalid")])
def test_answer_tier_layers(reference, prediction, kind, expected):
    assert answer_tier(reference, prediction, kind, RULES) == expected


def test_normalize_tokens_are_order_free_and_keep_irregulars():
    assert sorted(normalize_tokens("The Lungs, upper right!")) == sorted(normalize_tokens("right upper lung"))
    assert normalize_tokens("Twenty-one kidneys") == ["21", "kidney"]
    assert normalize_tokens("yes class pelvis analysis") == ["yes", "class", "pelvis", "analysis"]
    assert normalize_tokens("urinary bladder", DEFAULT_RULES["aliases"]) == ["bladder"]
    assert normalize_tokens(None) == [] and normalize_tokens(4) == []


def test_count_and_box_parsing():
    assert parse_count("2") == 2 and parse_count("Two") == 2 and parse_count(" 2 ") == 2
    assert parse_count("Two lungs") is None and parse_count("2 or 3") is None and parse_count(None) is None
    assert parse_boxes("Opacity.\nLocalization: [[1, 2, 3, 4]]", [10, 10]) == [[1.0, 2.0, 3.0, 4.0]]
    assert parse_boxes("Opacity. Localization: [[1, 2, 3, 4]]", [10, 10]) == []
    assert parse_boxes("Localization: [[1, 2, 3, 4]]\nLocalization: [[0, 0, 1, 1]]", [10, 10]) == []
    assert parse_boxes("Localization: [[9, 9, 11, 12]]", [10, 10]) == [] and parse_boxes("", [10, 10]) == []
    assert parse_boxes("Localization: [[1, 2, 3, 4], [5, 5, 6, 6]]", [10, 10]) == [[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 6.0, 6.0]]


def test_localization_dilutes_extra_boxes():
    assert localize("Localization: [[0, 0, 2, 2]]", [[0, 0, 2, 2]], [4, 4], 0.5) == {
        "predicted": [[0.0, 0.0, 2.0, 2.0]], "iou": 1.0, "success": True}
    edge = localize("Localization: [[0, 0, 2, 2], [3, 3, 4, 4]]", [[0, 0, 2, 2]], [4, 4], 0.5)
    assert edge["success"] is True and edge["iou"] == 0.5
    extra = localize("Localization: [[0, 0, 2, 2], [3, 3, 4, 4], [0, 3, 1, 4]]", [[0, 0, 2, 2]], [4, 4], 0.5)
    assert extra["success"] is False and extra["iou"] == pytest.approx(1 / 3)
    assert localize("No box.", [[0, 0, 2, 2]], [4, 4], 0.5) == {"predicted": [], "iou": 0.0, "success": False}


def test_delegation_reads_the_turn_history():
    assert delegation(research(SEALED)) == {"attempted": True, "sealed": True}
    assert delegation(research(FAILED)) == {"attempted": True, "sealed": False}
    assert delegation([{"role": "user", "content": "answer"}]) == {"attempted": False, "sealed": False}
    assert delegation(None) == {"attempted": None, "sealed": None}
    assert delegation(research(SEALED), [0, 1]) == {"attempted": True, "sealed": False}


def test_score_counts_only_answers_backed_by_a_sealed_job(tmp_path):
    raw, lock = raw_source(tmp_path, {
        "train": [row(1, "b", "What modality is used to take this image?", "CT", "Modality")],
        "validation": [row(6, "c", "What modality is used to take this image?", "CT", "Modality")],
        "test": [row(2, "a", "Where is the liver?", "Left", "Position"),
                 row(3, "a", "How many organs are there in this image?", "2", "Quantity"),
                 row(4, "a", "What modality is used to take this image?", "CT", "Modality"),
                 row(5, "a", "Which organ is this?", "Lung", "KG", base_type="kvqa")]},
        {"a": {"Liver": [1, 1, 2, 2]}})
    out = tmp_path / "data"
    delegated.import_slake_delegated(raw, out, source_lock=lock, cohort_size=1)
    dataset = load_dataset(out, with_targets=True)
    answers = {"slake-test-000002": ("Left", "Opacity there.\nLocalization: [[1, 1, 3, 3]]", research(SEALED)),
               "slake-test-000003": ("2", "Two organs.", []),
               "slake-test-000004": ("X-Ray", "It is a radiograph.", research(FAILED)),
               "slake-test-000005": ("Lung", "Lung.", [])}
    dataset.episodes = [episode for episode in dataset.episodes if episode.id in answers]
    decisions, histories = {}, {}
    direct = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
    for eid, (answer, summary, history) in answers.items():
        history = history or direct
        decisions[eid] = [{"turn_id": "t1", "termination": "completed", "message_range": [0, len(history)],
                           "decision": {"answer": answer, "citations": [], "reasoning_summary": summary}}]
        histories[eid] = history
    turns = score_slake_delegated(dataset, decisions, histories=histories)["per_episode"]
    assert turns["slake-test-000005"]["turns"] == [{"turn_id": "t1", "excluded": "knowledge_question", "termination": "completed"}]
    assert turns["slake-test-000002"]["turns"][0]["correct"] and turns["slake-test-000002"]["turns"][0]["localization"]["success"]
    assert turns["slake-test-000003"]["turns"][0]["rule_correct"] and not turns["slake-test-000003"]["turns"][0]["correct"]
    assert turns["slake-test-000003"]["turns"][0]["count"] == {"gold": 2, "prediction": 2, "correct": True, "absolute_error": 0}
    assert turns["slake-test-000004"]["turns"][0]["answer_tier"] == "residual"
    assert turns["slake-test-000004"]["turns"][0]["delegation"] == {"attempted": True, "sealed": False}
    assert turns["slake-test-000002"]["turns"][0]["delegation"] == {"attempted": True, "sealed": True}
    aggregate = score_slake_delegated(dataset, decisions, histories=histories)["aggregate"]
    assert aggregate["n_expected"] == 3 and aggregate["delegation"] == {"sealed": 1, "failed": 1, "missing": 1}
    assert aggregate["rule_correct_count"] == 2 and aggregate["answer_correct_count"] == 1
    # Rules decide two answers and leave the wrong free-form one to the judge.
    assert aggregate["answer_tiers"]["exact"] == 2 and aggregate["answer_tiers"]["residual"] == 1
    assert aggregate["localization"] == {"n": 1, "mIoU": 1.0, "acc_at_0_5": 1.0}
    assert aggregate["counting"] == {"n": 1, "accuracy": 1.0, "parse_rate": 1.0, "mae": 0.0}
    assert aggregate["by_content_type"]["Modality"] == {"n": 1, "rule_correct": 0}
    assert aggregate["by_content_type"]["Position"] == {"n": 1, "rule_correct": 1}
    assert aggregate["by_answer_type"]["open"] == {"n": 3, "rule_correct": 2, "correct": 1}
    unknown = score_slake_delegated(dataset, decisions)["aggregate"]
    assert unknown["delegation"] == {"unknown": 3} and unknown["answer_correct"] == 0.0


def test_fake_run_scores_like_a_direct_call(tmp_path, monkeypatch):
    source, _, _ = built_dataset(tmp_path, monkeypatch)
    dataset = load_dataset(source, with_targets=True)
    replies = [decision("t1", dataset.targets[episode.id].turns["t1"]["answer"]) for episode in dataset.episodes]
    run = execute(source, FakeModel(*replies), runs_root=tmp_path / "runs")
    assert _eval_run(run) == 0
    scored = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["scored"]
    decisions, histories = {}, json.loads((run / "messages.json").read_text(encoding="utf-8"))
    for item in lines(run / "decisions.jsonl"):
        decisions.setdefault(item["episode_id"], []).append(item)
    expected = score_slake_delegated(dataset, decisions, histories=histories)
    assert scored["per_episode"] == expected["per_episode"]
    assert all(scored["aggregate"][key] == value for key, value in expected["aggregate"].items())
    # Without a delegated job a rule-correct answer is still not a scored answer.
    assert scored["aggregate"]["delegation"] == {"missing": 200}
    assert scored["aggregate"]["rule_correct"] == 1.0 and scored["aggregate"]["answer_correct"] == 0.0
