"""Existing frozen snapshot preparation helpers; evaluator access is explicit.

These are preparation-only helpers. Input preflight must use inputs.py instead.
"""
from pathlib import Path
import hashlib
import json
from ..data import EvalConfig, load_dataset, validate_dataset
from ..runner import LEGACY_DECISION_PROMPT as DECISION_PROMPT
from ..importers.mimic_cxr import safe_path

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                   separators=(",", ":")).encode()).hexdigest()


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def identity(dataset: Path, ids: list[str], *, include_targets: bool = False) -> dict:
    ds = load_dataset(dataset, with_targets=include_targets)
    by_id = {ep.id: ep for ep in ds.episodes}
    if len(ids) != len(set(ids)) or any(eid not in by_id for eid in ids):
        raise ValueError("duplicate or missing frozen episode")
    selected = [by_id[eid] for eid in ids]
    images = {}
    for ep in selected:
        if len(ep.turns) != 1 or len(ep.turns[0].evidence) != 1:
            raise ValueError(f"unexpected PathVQA observation shape: {ep.id}")
        relative = ep.turns[0].evidence[0].file
        path = (dataset / relative).resolve()
        if dataset.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"unsafe or missing image: {ep.id}")
        images[relative] = digest(path)
    report = json.loads((dataset / "import_report.json").read_text(encoding="utf-8"))
    instruction = (dataset / "instructions.txt").read_text(encoding="utf-8")
    public = {"source_repository": report["repository"], "source_revision": report["revision"],
            "dataset_json_sha256": digest(dataset / "dataset.json"),
            "episodes_jsonl_sha256": digest(dataset / "episodes.jsonl"),
            "eval_json_sha256": digest(dataset / "eval.json"),
            "instruction_sha256": canonical(instruction),
            "system_sha256": canonical(instruction + "\n\n" + DECISION_PROMPT),
            "selected_episodes_sha256": canonical([ep.model_dump(mode="json") for ep in selected]),
            "images": images}
    if include_targets:
        public["evaluation_identity"] = {"targets_jsonl_sha256": digest(dataset / "targets.jsonl"),
            "selected_targets_sha256": canonical([ds.targets[eid].model_dump(mode="json") for eid in ids]),
            "question_types": {kind: sum(1 for eid in ids
                if ds.targets[eid].turns["t1"]["question_type"] == kind) for kind in ("binary", "open")}}
    return public


def prepare_pathvqa(dataset: Path, lock_path: Path) -> dict:
    frozen = json.loads(lock_path.read_text(encoding="utf-8"))
    ids = frozen["episode_ids"]
    if frozen.get("question_types") != {"binary": 49, "open": 51}:
        raise ValueError("unexpected frozen cohort")
    ds = load_dataset(dataset, with_targets=True)
    if ds.info.splits["automedbench_test_500"] != [eid for eid in ds.info.splits["test"]
                                                    if eid in set(ds.info.splits["automedbench_test_500"])]:
        raise ValueError("frozen 500-case order changed")
    if len(ds.info.splits["automedbench_test_500"]) != 500 or not set(ids) <= set(ds.info.splits["automedbench_test_500"]):
        raise ValueError("cohort differs from frozen 500-case pool")
    public = identity(dataset, ids)
    evaluation = identity(dataset, ids, include_targets=True)["evaluation_identity"]
    expected = {"schema": "ama-pathvqa-cohort-v2", "episode_ids": ids,
                "question_types": frozen["question_types"],
                "public_identity": public, "evaluation_identity": evaluation}
    if frozen.get("public_identity") != public or frozen.get("evaluation_identity") != evaluation:
        raise ValueError("dataset differs from frozen cohort lock")
    return expected


def verify(dataset: Path, lock_path: Path) -> dict:
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["public_identity"] != identity(dataset, lock["episode_ids"]):
        raise ValueError("PathVQA public inputs, images, instructions, or dataset changed")
    return lock


def verify_snapshot(dataset_dir: Path, manifest_path: Path, lock: dict) -> dict:
    """Pin the file list first, then check bytes and native AMA task structure."""
    if digest(manifest_path) != lock['transfer_manifest_sha256']:
        raise ValueError('transfer manifest differs from the frozen snapshot')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    files = manifest['files']
    paths = [row['path'] for row in files]
    if len(files) != lock['file_count'] or len(set(paths)) != len(paths):
        raise ValueError('snapshot file count or uniqueness mismatch')
    root = dataset_dir.resolve()
    for row in files:
        path = safe_path(root, row['path'])
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('snapshot file size or SHA256 mismatch')
    if validate_dataset(root):
        raise ValueError('snapshot is not a valid AMA dataset')
    dataset = load_dataset(root, with_targets=True)
    episodes = dataset.select(split=lock['split'])
    if len(episodes) != len(dataset.episodes) or len(episodes) != lock['episodes']:
        raise ValueError('snapshot episode count or split mismatch')
    if any(len(ep.turns) != 1 for ep in episodes):
        raise ValueError('expected one turn per study')
    images = sum(bool(e.file) for ep in episodes for e in ep.turns[0].evidence)
    if images != lock['images'] or set(dataset.targets) != {ep.id for ep in episodes}:
        raise ValueError('snapshot image count or target coverage mismatch')
    if not isinstance(dataset.eval_config, EvalConfig) or dataset.eval_config.scorer != lock['scorer']:
        raise ValueError('snapshot scorer mismatch')
    return {'snapshot': lock['snapshot'], 'verified_files': len(files),
            'episodes': len(episodes), 'images': images, 'sha256_mismatches': 0}
