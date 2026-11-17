"""MedFrameQA native single-case run assembly, evaluated by AMA."""
import json
from pathlib import Path

from ama.cli import _eval_run
from ama.recorder import write_json


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _decision(path: Path) -> dict:
    rows = [json.loads(line) for line in (path / "decisions.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"expected one decision: {path}")
    return rows[0]


def merge_batch(root: Path, batch: dict) -> Path:
    """Create a standard run from saved one-case runs; never edit the originals."""
    ids = batch["episode_ids"]
    paths = {case_id: Path(batch["runs"][case_id]) for case_id in ids}
    rows = [_decision(paths[case_id]) for case_id in ids]
    if [row["episode_id"] for row in rows] != ids:
        raise ValueError("case order differs from the selected cohort")
    manifests = [_read(paths[case_id] / "manifest.json") for case_id in ids]
    keys = ("mode", "dataset_dir", "model", "model_config", "timeout", "max_calls",
            "tools", "output_contract_version", "log_schema_version")
    if any(any(manifest[key] != manifests[0][key] for key in keys)
           for manifest in manifests[1:]):
        raise ValueError("shard configurations differ")
    merged = root / "merged"
    merged.mkdir(exist_ok=True)
    manifest = dict(manifests[0])
    manifest.update(run_id=root.name, episode_ids=ids,
                    expected_turns={case_id: ["t1"] for case_id in ids},
                    termination="completed" if all(row["termination"] == "completed" for row in rows)
                    else "completed_with_errors")
    write_json(merged / "manifest.json", manifest)
    histories = {}
    for case_id in ids:
        one = _read(paths[case_id] / "messages.json")
        if set(one) != {case_id}:
            raise ValueError(f"wrong message episode in {paths[case_id]}")
        histories[case_id] = one[case_id]
    write_json(merged / "messages.json", histories)
    with (merged / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (merged / "diagnostics.jsonl").open("w", encoding="utf-8") as stream:
        for case_id in ids:
            stream.write((paths[case_id] / "diagnostics.jsonl").read_text(encoding="utf-8"))
    _eval_run(merged)
    return merged
