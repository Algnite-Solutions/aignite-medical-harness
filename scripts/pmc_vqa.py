"""Replay the PMC-VQA selection, project a portable dataset and evaluate frozen runs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

from ama.cli import _eval_run, _load_dotenv
from ama.data import load_dataset, validate_dataset
from ama.recorder import write_json
from ama.regression.inputs import digest as _sha
from ama.runner import execute, run_protocol

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "pmc-vqa"
SCORER = "pmc_vqa_choice_v1"
TABLES = ("episodes.jsonl", "targets.jsonl", "provenance.jsonl")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")


def _episode_index(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    index = {row["id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"duplicate IDs in {path.name}")
    return index


def _verify_split(folder, ids):
    if read(folder / "dataset.json")["splits"] != {"test": ids}:
        raise ValueError("dataset split does not match ordered records")


def tables(folder):
    result = {name: _episode_index(folder / name) for name in TABLES}
    ids = list(result[TABLES[0]])
    if any(list(table) != ids for table in result.values()):
        raise ValueError("episode, target and provenance IDs or order differ")
    _verify_split(folder, ids)
    if read(folder / "eval.json")["scorer"] != SCORER:
        raise ValueError("unexpected PMC-VQA scorer")
    return result


def verify_source(raw, folder):
    """Cross-check the locked production split against visible evidence and private gold."""
    lock = read(BENCH / "source.lock.json")["dataset"]
    csv_path = raw / "test_clean.csv"
    if _sha(csv_path) != lock["annotations"]["sha256"]:
        raise ValueError("source CSV changed")
    errors = validate_dataset(folder)
    if errors:
        raise ValueError(errors)
    episodes, targets, provenance = tables(folder).values()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    skips = read(folder / "import_report.json")["skipped"]
    skipped_ids = set(skips)
    source_images = {}
    exported_images = {}
    for row_no, row in enumerate(rows, start=1):
        eid = f"pmc-vqa-test-clean-{row_no:06d}"
        if eid not in episodes:
            if eid not in skipped_ids:
                raise ValueError(f"unaccounted source row {row_no}")
            continue
        p = provenance[eid]
        turn, = episodes[eid]["turns"]
        img, question, options = turn["evidence"]
        # The pinned test_clean CSV has no correctness markers. Compare the
        # complete visible projection so an appended caption/answer also fails.
        expected = [f"{c}: {row['Choice ' + c].strip().split(':', 1)[1].strip()}" for c in "ABCD"]
        if (set(turn) != {"id", "evidence"} or turn["id"] != "t1"
                or set(img) != {"id", "type", "file"} or (img["id"], img["type"]) != ("image", "image")
                or question != {"id": "question", "type": "text", "text": row["Question"].strip()}
                or options != {"id": "options", "type": "text", "text": "\n".join(expected)}
                or targets[eid]["turns"]["t1"]["answer"]["choice"] != row["Answer_label"].strip()
                or p["source_row"] != row_no or p["figure_path"] != row["Figure_path"]):
            raise ValueError(f"source projection changed for {eid}")
        name = row["Figure_path"]
        path = img["file"]
        if name not in source_images:
            source_images[name] = _sha(raw / "images" / name)
        if path not in exported_images:
            exported_images[path] = _sha(folder / path)
        if not (source_images[name] == exported_images[path] == p["image_sha256"]):
            raise ValueError(f"original image changed for {eid}")
    if len(episodes) + len(skipped_ids) != len(rows):
        raise ValueError("invalid source row accounting")
    return {"verified_questions": len(episodes), "verified_artifacts": len(exported_images),
            "source_rows": len(rows), "skipped": len(skipped_ids)}


def selected_ids(ids, excluded):
    return sorted(set(ids) - set(excluded), key=lambda eid: (
        hashlib.sha256(f"42:{eid}".encode()).digest(), eid))[:200]


def _image_hashes(folder, episodes, ids):
    image_hashes = {}
    folder = folder.resolve()
    for eid in ids:
        evidence = episodes[eid]["turns"][0]["evidence"][0]
        image_path = (folder / evidence["file"]).resolve()
        if folder not in image_path.parents:
            raise ValueError("image outside dataset")
        if evidence["file"] not in image_hashes:
            image_hashes[evidence["file"]] = _sha(image_path)
    return image_hashes


def _input_digest(folder, episodes, ids, image_hashes):
    return fingerprint([_sha(folder / "instructions.txt"), [episodes[e] for e in ids], image_hashes])


def package_identity(folder, indexed, ids):
    episodes, targets, provenance = indexed.values()
    image_hashes = _image_hashes(folder, episodes, ids)
    for eid in ids:
        figure = episodes[eid]["turns"][0]["evidence"][0]["file"]
        if image_hashes[figure] != provenance[eid]["image_sha256"]:
            raise ValueError(f"image checksum mismatch for {eid}")
    return {
        "input_sha256": _input_digest(folder, episodes, ids, image_hashes),
        "evaluator_sha256": fingerprint([_sha(folder / "eval.json"), [targets[e] for e in ids]]),
        "provenance_sha256": fingerprint([provenance[e] for e in ids]),
    }


def make_lock(folder, audit_path):
    indexed = tables(folder)
    provenance = indexed["provenance.jsonl"]
    report = read(folder / "import_report.json")
    source = read(BENCH / "source.lock.json")["dataset"]
    if (report["source"]["revision"] != source["revision"] or report["source"]["split"] != "test_clean"
            or report["source"]["source_lock_sha256"] != _sha(BENCH / "source.lock.json")
            or report["source"]["annotations_sha256"] != source["annotations"]["sha256"]
            or report["source_rows"] != len(provenance) + len(report["skipped"])):
        raise ValueError("expected an accounted full test_clean import")
    audit = read(audit_path)
    excluded = audit["excluded"]
    if set(excluded) - set(provenance):
        raise ValueError("unknown visual audit exclusion")
    ids = selected_ids(provenance, excluded)
    if len(ids) != 200:
        raise ValueError("AMA test200 requires 200 eligible questions")
    selected = [provenance[e] for e in ids]
    return {
        "name": "AMA test200", "source_split": "test_clean", "seed": 42,
        "selection": "Ascending SHA256(UTF8('42:'+episode_id)), then episode_id, first 200 eligible rows",
        "source_revision": read(BENCH / "source.lock.json")["dataset"]["revision"],
        "visual_audit_sha256": _sha(audit_path), "count": len(ids),
        "unique_figures": len({p["figure_path"] for p in selected}),
        "unique_articles": len({p["pmcid"] for p in selected if p["pmcid"]}),
        "episode_ids": ids,
        "source_rows": [[p["source_row"], p["figure_path"], p["pmcid"]] for p in selected],
        **package_identity(folder, indexed, ids),
    }


def export_subset(source, ids, out, *, name, identity=None, attribution=None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected distinct nonempty selection")
    indexed = tables(source)
    actual = package_identity(source, indexed, ids)
    if identity and any(identity[k] != v for k, v in actual.items()):
        raise ValueError("source differs from cohort lock")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pmc-vqa-", dir=out.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for filename, rows in indexed.items():
            _jsonl(stage / filename, [rows[e] for e in ids])
        for filename in ("instructions.txt", "eval.json"):
            shutil.copyfile(source / filename, stage / filename)
        paths = {indexed["episodes.jsonl"][e]["turns"][0]["evidence"][0]["file"] for e in ids}
        for filename in paths:
            dest = stage / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / filename, dest)
        write_json(stage / "dataset.json", {"name": name, "schema": "ama-dataset", "splits": {"test": ids}})
        if attribution:
            approval = read(attribution)
            report = read(source / "import_report.json")["source"]
            qa = approval["dataset"]
            if qa["revision"] != report["revision"] or qa["source_sha256"] != report["annotations_sha256"]:
                raise ValueError("demo attribution covers a different source")
            for sample in approval["samples"]:
                origin = indexed["provenance.jsonl"][sample["episode_id"]]
                if any(origin[key] != sample[key] for key in ("pmcid", "figure_path", "image_sha256")):
                    raise ValueError("demo authorization does not match the original figure")
            shutil.copyfile(attribution, stage / "attribution.json")
        errors = validate_dataset(stage)
        if errors or package_identity(stage, tables(stage), ids) != actual:
            raise ValueError(f"invalid exported subset: {errors}")
        stage.rename(out)
    return {"questions": len(ids), "images": len(paths), **actual}


def _verify_frozen_order(episodes, lock):
    ids = lock["episode_ids"]
    if not ids or list(episodes) != ids or lock["count"] != len(ids):
        raise ValueError("dataset coverage/order differs from frozen cohort")
    return ids


def verify_frozen_input(folder, lock):
    """Bind model-visible episodes, instructions and image bytes to the existing lock."""
    episodes = _episode_index(folder / "episodes.jsonl")
    ids = _verify_frozen_order(episodes, lock)
    _verify_split(folder, ids)
    if _input_digest(folder, episodes, ids, _image_hashes(folder, episodes, ids)) != lock["input_sha256"]:
        raise ValueError("dataset input differs from frozen cohort")


def verify_frozen(folder, lock):
    indexed = tables(folder)
    ids = _verify_frozen_order(indexed["episodes.jsonl"], lock)
    if any(lock[k] != v for k, v in package_identity(folder, indexed, ids).items()):
        raise ValueError("dataset input, evaluator or provenance differs from frozen cohort")


def evaluate(run, lock):
    manifest = read(run / "manifest.json")
    ids = lock["episode_ids"]
    if (manifest["episode_ids"] != ids or manifest["expected_turns"] != {e: ["t1"] for e in ids}
            or manifest["termination"] == "running"):
        raise ValueError("run has different coverage/order or is still running")
    folder = Path(manifest["dataset_dir"])
    verify_frozen(folder, lock)
    _, protocol = run_protocol(load_dataset(folder), version=3)
    if (manifest["mode"] != "run" or manifest["max_calls"] != 1 or manifest.get("tools")
            or manifest.get("remote_tools") or manifest.get("research")
            or manifest.get("output_protocol") != protocol
            or read(run / "pmc-vqa-cohort.json") != {"lock_sha256": fingerprint(lock)}):
        raise ValueError("inference protocol or recorded cohort differs from baseline")
    _eval_run(run)
    return read(run / "metrics.json")["scored"]["aggregate"]


class FixedA:
    """Offline control for the standard Decision, recorder and scorer paths."""
    name = "fixed-a"
    config = {"strategy": "always answer A", "http_requests": 0}
    timeout = None

    def complete(self, history, tools=None):
        decision = {"answer": {"choice": "A"}, "citations": [],
                    "reasoning_summary": "Offline constant-choice control."}
        return {"role": "assistant", "content": json.dumps(decision)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("verify", "freeze", "prepare", "demo", "run", "batch", "merge", "eval"):
        p = sub.add_parser(name)
        if name != "eval":
            p.add_argument("--dataset", required=True, type=Path)
        if name == "verify":
            p.add_argument("--source", type=Path, required=True)
        if name in ("prepare", "freeze", "demo"):
            p.add_argument("--out", type=Path, required=True)
        if name in ("prepare", "freeze"):
            p.add_argument("--audit", type=Path, default=BENCH / "visual-audit.json")
        if name in ("prepare", "run", "batch", "merge", "eval"):
            p.add_argument("--lock", type=Path, default=BENCH / "test200.lock.json")
        if name in ("batch", "merge"):
            p.add_argument("--campaign", type=Path, required=True, help="one private directory per model and cohort")
        if name == "run":
            model = p.add_mutually_exclusive_group(required=True)
            model.add_argument("--model")
            model.add_argument("--fixed-a", action="store_true", help="offline constant-choice control")
            p.add_argument("--runs-root", type=Path, required=True)
        if name == "batch":
            p.add_argument("--model", required=True)
            p.add_argument("--limit", type=int, help="only process the first N frozen IDs, including earlier attempts")
        if name in ("run", "batch"):
            p.add_argument("--config", type=Path, default=Path("ama.json"))
            p.add_argument("--workers", type=int, default=1,
                           help="one worker runs in the foreground for prompt Ctrl+C (default: 1)")
            p.add_argument("--timeout", type=float, default=180, help="one-request timeout in seconds")
        if name == "eval":
            p.add_argument("--run", required=True, type=Path)
    a = parser.parse_args()
    if a.cmd == "verify":
        result = verify_source(a.source, a.dataset)
    elif a.cmd == "demo":
        ids = [row["episode_id"] for row in read(BENCH / "demo-sources.json")["samples"]]
        if not 1 <= len(ids) <= 3:
            raise ValueError("expected one to three attributed demo questions")
        result = export_subset(a.dataset, ids, a.out, name="pmc_vqa_demo",
                               attribution=BENCH / "demo-sources.json")
    elif a.cmd == "freeze":
        candidate = make_lock(a.dataset, a.audit)
        with a.out.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(candidate, indent=2, ensure_ascii=False) + "\n")
        result = {"count": candidate["count"], "lock": str(a.out)}
    elif a.cmd == "prepare":
        lock = read(a.lock)
        if make_lock(a.dataset, a.audit) != lock:
            raise ValueError("selection, audit, or source content differs from frozen lock")
        result = export_subset(a.dataset, lock["episode_ids"], a.out, name="pmc_vqa_test200", identity=lock)
    elif a.cmd == "merge":
        from scripts.pmc_vqa_batch import merge_campaign
        result = merge_campaign(a.dataset, read(a.lock), a.campaign)
    elif a.cmd in ("run", "batch"):
        lock = read(a.lock)
        if a.cmd == "run" and a.fixed_a:
            verify_frozen_input(a.dataset, lock)
            run = execute(a.dataset, FixedA(), episode_ids=lock["episode_ids"], runs_root=a.runs_root,
                          max_calls=1, concurrency=1, output_contract_version=3)
            if read(run / "manifest.json")["termination"] == "interrupted":
                raise KeyboardInterrupt
            write_json(run / "pmc-vqa-cohort.json", {"lock_sha256": fingerprint(lock)})
            result = {"run": str(run), "metrics": evaluate(run, lock)}
        else:
            from scripts.pmc_vqa_batch import merge_campaign, run_batch
            _load_dotenv()
            if a.cmd == "run":
                a.runs_root.mkdir(parents=True, exist_ok=True)
                a.campaign = Path(tempfile.mkdtemp(prefix="pmc-vqa-", dir=a.runs_root))
            # The batch CLI is piped to a JSON gate. Native workers print their run paths.
            with redirect_stdout(sys.stderr) if a.cmd == "batch" else nullcontext():
                result = run_batch(a.dataset, lock, a.campaign, a.model, a.config, workers=a.workers,
                                   timeout=a.timeout, limit=getattr(a, "limit", None))
            if a.cmd == "run" and not result["remaining_in_prefix"]:
                result = merge_campaign(a.dataset, lock, a.campaign)
    else:
        result = evaluate(a.run, read(a.lock))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("PMC-VQA interrupted.", file=sys.stderr)
        raise SystemExit(130) from None
