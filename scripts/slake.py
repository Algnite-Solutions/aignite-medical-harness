"""Frozen SLAKE inputs, resumable native AMA runs, and offline evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

from ama.data import load_dataset
from ama.importers.slake import digest, write_json
from ama.model import Model, content
from ama.runner import execute, render
from ama.slake_prompt import SLAKE_STRING_ANSWER_PROMPT

DEFAULT_LOCK = Path("datasets/slake/optimized100.lock.json")


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def public_identity(dataset, ids):
    ds = load_dataset(dataset)
    by_id = {e.id: e for e in ds.episodes}
    if len(ids) != len(set(ids)) or not ids or any(eid not in by_id for eid in ids):
        raise ValueError("duplicate or missing cohort episode")
    images = {}
    for eid in ids:
        ep = by_id[eid]
        if len(ep.turns) != 1 or len(ep.turns[0].evidence) != 1:
            raise ValueError("expected one image and one turn")
        relative = ep.turns[0].evidence[0].file
        path = (dataset / relative).resolve()
        if dataset.resolve() not in path.parents or not path.is_file():
            raise ValueError("unsafe or missing image")
        images[relative] = digest(path)
    return {"files": {name: digest(dataset / name) for name in
        ("dataset.json", "episodes.jsonl", "instructions.txt")}, "images": images}


def evaluation_identity(dataset, ids):
    ds = load_dataset(dataset, with_targets=True)
    if ds.eval_config is None or ds.eval_config.scorer != "open_qa":
        raise ValueError("unexpected SLAKE scorer")
    selected = [ds.targets[eid].model_dump(mode="json") for eid in ids]
    return {"targets_sha256": digest(dataset / "targets.jsonl"),
        "eval_sha256": digest(dataset / "eval.json"), "selected_sha256": canonical(selected),
        "answer_types": dict(Counter(ds.targets[eid].turns["t1"]["answer_type"] for eid in ids))}


def freeze(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"refusing to change frozen identity: {path}")
    else:
        write_json(path, value)


def prepare(dataset, lock_path, evaluation_path):
    ds = load_dataset(dataset, with_targets=True)
    public = verify(dataset, lock_path)
    evaluation = evaluation_identity(dataset, public["episode_ids"])
    freeze(evaluation_path, evaluation)
    return public


def verify(dataset, lock_path):
    lock = read(lock_path)
    if lock.get("decision_prompt_sha256") != hashlib.sha256(SLAKE_STRING_ANSWER_PROMPT.encode()).hexdigest():
        raise ValueError("SLAKE answer prompt changed")
    if lock["public_identity"] != public_identity(dataset, lock["episode_ids"]):
        raise ValueError("public inputs, image, prompt or episode order changed")
    return lock


def attempts(case):
    paths = sorted(case.iterdir()) if case.exists() else []
    if any(not p.is_dir() or p.name != f"attempt-{i:02d}" for i, p in enumerate(paths, 1)) or len(paths) > 3:
        raise ValueError(f"orphan or excessive attempts: {case}")
    return paths


def read_attempt(path, eid, alias, config):
    native = list(path.iterdir())
    if len(native) != 1 or not native[0].is_dir():
        raise ValueError(f"uncertain request, inspect before resume: {path}")
    native = native[0]
    m = read(native / "manifest.json")
    rows = lines(native / "decisions.jsonl")
    if m["termination"] == "running" or m["episode_ids"] != [eid] or m["model"] != alias or \
            m["model_config"] != config or m["max_calls"] != 1 or m["timeout"] != 300 or m["tools"] is not None:
        raise ValueError(f"inconsistent or unfinished attempt: {native}")
    if len(rows) != 1 or rows[0]["episode_id"] != eid or rows[0]["turn_id"] != "t1":
        raise ValueError(f"invalid attempt decisions: {native}")
    return rows[0], native


def transient(row):
    if row["termination"] != "api_error":
        return False
    error = row.get("error") or ""
    match = re.search(r"HTTP (\d+)", error)
    return bool((match and int(match[1]) in {408, 429, 500, 502, 503, 504}) or
        (match and 500 <= int(match[1]) < 600) or "connection failed" in error)


def configuration_error(row):
    return row["termination"] == "api_error" and bool(re.search(r"HTTP (400|401|403|404|422)\b", row.get("error") or ""))


def batch_state(batch, lock, alias, config):
    result = {}
    expected = {f"{i:03d}-{eid}" for i, eid in enumerate(lock["episode_ids"], 1)}
    extras = {p.name for p in batch.iterdir()} - expected - {"protocol.json", "aggregate"}
    if extras:
        raise ValueError(f"unknown batch entries: {sorted(extras)}")
    gap = False
    for i, eid in enumerate(lock["episode_ids"], 1):
        paths = attempts(batch / f"{i:03d}-{eid}")
        records = [(*read_attempt(p, eid, alias, config), p) for p in paths]
        if records and gap:
            raise ValueError("out-of-order attempts")
        if any(not transient(row) for row, _, _ in records[:-1]):
            raise ValueError(f"received answer was regenerated: {eid}")
        if not records:
            gap = True
        result[eid] = records
    return result


def run(dataset, lock_path, root, config_path, alias, *, acknowledge_interrupted=False):
    lock = verify(dataset, lock_path)
    prompt = SLAKE_STRING_ANSWER_PROMPT
    model = Model.from_config(alias, config_path, timeout=300)
    if model.config.get("temperature") != 0 or model.config.get("max_tokens") != 8192:
        raise ValueError("requires temperature=0 and max_tokens=8192")
    batch = root / alias
    batch.mkdir(parents=True, exist_ok=True)
    code_root = Path(__file__).resolve().parents[1]
    code_files = (
        "scripts/slake.py", "src/ama/runner.py", "src/ama/model.py", "src/ama/importers/slake.py",
        "src/ama/scorer.py",
        *(str(p.relative_to(code_root)) for p in sorted((code_root / "src/ama/evaluation").rglob("*.py"))),
    )
    protocol = {"schema": "slake-optimized-run-v1", "alias": alias, "model_config": model.config,
        "lock_sha256": canonical(lock), "timeout": 300, "max_calls": 1,
        "interval_seconds": 1, "max_attempts": 3,
        "decision_prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "code_identity": {p: digest(code_root / p) for p in code_files}}
    freeze(batch / "protocol.json", protocol)
    state = batch_state(batch, lock, alias, model.config)
    for records in state.values():
        for row, _, path in records:
            if row["termination"] == "interrupted" and not acknowledge_interrupted:
                raise RuntimeError(f"interrupted record; use --acknowledge-interrupted after review: {path}")
            if configuration_error(row):
                raise RuntimeError(f"provider configuration error; inspect {path}")
    for i, eid in enumerate(lock["episode_ids"], 1):
        records = state[eid]
        if records and (not transient(records[-1][0]) or len(records) >= 3):
            continue
        for number in range(len(records) + 1, 4):
            if number > 1:
                print(f"{alias}: {eid} retry_wait_seconds={2 ** (number - 1)}", flush=True)
                time.sleep(2 ** (number - 1))
            attempt = batch / f"{i:03d}-{eid}" / f"attempt-{number:02d}"
            attempt.mkdir(parents=True)
            execute(dataset, model, episode_ids=[eid], runs_root=attempt, max_calls=1,
                    decision_prompt=prompt, output_contract_version=2)
            row, _ = read_attempt(attempt, eid, alias, model.config)
            print(f"{alias}: {i}/{len(lock['episode_ids'])} attempt={number} {row['termination']}", flush=True)
            if row["termination"] == "interrupted":
                raise KeyboardInterrupt(f"batch stopped: {attempt}")
            if configuration_error(row):
                raise RuntimeError(f"provider rejected configuration: {attempt}")
            if not transient(row):
                break
        if i < len(lock["episode_ids"]):
            time.sleep(1)


def smoke(dataset, lock_path, root, config_path, alias):
    lock = verify(dataset, lock_path)
    prompt = SLAKE_STRING_ANSWER_PROMPT
    model = Model.from_config(alias, config_path, timeout=300)
    if model.config.get("temperature") != 0 or model.config.get("max_tokens") != 8192:
        raise ValueError("smoke must use the formal request configuration")
    path = root / "smoke" / alias
    if path.exists():
        raise FileExistsError(path)
    native = execute(dataset, model, episode_ids=lock["episode_ids"][:1], runs_root=path, max_calls=1,
                     decision_prompt=prompt, output_contract_version=2)
    row = lines(native / "decisions.jsonl")[0]
    if row["termination"] != "completed":
        raise RuntimeError(f"smoke failed; inspect {native}")
    return native


def compare(dataset, lock_path, evaluation_path, root, aliases, out, *, allow_partial=False):
    from ama.cli import _eval_run

    lock = verify(dataset, lock_path)
    if read(evaluation_path) != evaluation_identity(dataset, lock["episode_ids"]):
        raise ValueError("evaluation identity changed")
    ds = load_dataset(dataset)
    by_id = {e.id: e for e in ds.episodes}
    summaries = []
    for alias in aliases:
        batch = root / alias
        protocol = read(batch / "protocol.json")
        if protocol["lock_sha256"] != canonical(lock) or protocol["alias"] != alias:
            raise ValueError("batch cohort changed")
        prompt = SLAKE_STRING_ANSWER_PROMPT
        if protocol.get("decision_prompt_sha256") != hashlib.sha256(prompt.encode()).hexdigest():
            raise ValueError("decision prompt changed")
        config = protocol["model_config"]
        if protocol["timeout"] != 300 or protocol["max_calls"] != 1 or protocol["interval_seconds"] != 1 or \
                protocol["max_attempts"] != 3 or config.get("temperature") != 0 or config.get("max_tokens") != 8192:
            raise ValueError("request protocol changed")
        state = batch_state(batch, lock, alias, config)
        rows, histories, events, ledger, native_runs = [], {}, [], [], []
        for eid in lock["episode_ids"]:
            records = state[eid]
            if not records:
                if not allow_partial:
                    raise ValueError(f"missing case: {eid}; use --allow-partial for a diagnostic summary")
                rows.append({"episode_id": eid, "turn_id": "t1", "decision": None,
                    "termination": "not_executed", "error": "batch stopped", "model_calls": 0, "duration_ms": 0, "usage": None})
                continue
            expected = render(by_id[eid].turns[0], dataset)
            expected.append('Final Decision turn_id: t1. Currently citeable evidence IDs: ["image"]')
            system = (dataset / "instructions.txt").read_text(encoding="utf-8") + "\n\n" + prompt
            for number, (row, native, _) in enumerate(records, 1):
                history = read(native / "messages.json")[eid]
                if len(history) < 2 or history[0] != {"role": "system", "content": system} or history[1].get("content") != content(expected):
                    raise ValueError(f"saved request identity differs: {native}")
                status = re.search(r"HTTP (\d+)", row.get("error") or "")
                ledger.append({"episode_id": eid, "attempt": number, "termination": row["termination"],
                    "http_status": int(status[1]) if status else None,
                    "configured_wait_before_seconds": 0 if number == 1 else 2 ** (number - 1),
                    "retryable": transient(row), "run_id": native.name,
                    "files": {p.name: digest(p) for p in native.iterdir() if p.is_file()}})
                native_runs.append(native)
            row, native, _ = records[-1]
            rows.append(row)
            histories[eid] = read(native / "messages.json")[eid]
            events.extend(lines(native / "diagnostics.jsonl"))
        if not native_runs:
            raise ValueError("no recorded requests")
        aggregate = batch / "aggregate"
        aggregate.mkdir(exist_ok=True)
        manifest = read(native_runs[0] / "manifest.json")
        manifest.update(run_id=f"slake-{alias}", dataset_dir=str(dataset.resolve()), episode_ids=lock["episode_ids"],
            expected_turns={eid: ["t1"] for eid in lock["episode_ids"]},
            termination="completed" if all(r["termination"] == "completed" for r in rows) else "completed_with_errors")
        write_json(aggregate / "manifest.json", manifest)
        write_json(aggregate / "messages.json", histories)
        for name, records in (("decisions.jsonl", rows), ("diagnostics.jsonl", events), ("attempts.jsonl", ledger)):
            (aggregate / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
        _eval_run(aggregate, "open_qa")
        usage = Counter()
        for native in native_runs:
            for r in lines(native / "decisions.jsonl"):
                if isinstance(r.get("usage"), dict):
                    usage.update(r["usage"])
        summaries.append({"alias": alias, "protocol": protocol,
            "termination_counts": dict(Counter(r["termination"] for r in rows)), "n_attempts": len(native_runs),
            "n_retries": len(native_runs) - sum(bool(v) for v in state.values()), "reported_usage": dict(usage),
            "api_error_statuses": dict(Counter(str(r["http_status"]) if r["http_status"] else "transport_or_other"
                for r in ledger if r["termination"] == "api_error")),
            "duration_ms_all_attempts": sum(r.get("duration_ms", 0) for p in native_runs for r in lines(p / "decisions.jsonl")),
            "aggregate": read(aggregate / "metrics.json")["scored"]["aggregate"],
            "files": {p.name: digest(p) for p in aggregate.iterdir() if p.is_file()}})
    result = {"schema": "slake-optimized-comparison-v1", "official_automedbench_score": False,
        "partial": any(r["termination_counts"].get("not_executed", 0) for r in summaries),
        "cohort_sha256": canonical(lock), "runs": summaries}
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "verify", "smoke", "run", "eval", "compare"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    p.add_argument("--evaluation-lock", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/slake-optimized100"))
    p.add_argument("--config", type=Path, default=Path("datasets/slake/models.json"))
    p.add_argument("--alias", action="append", default=[])
    p.add_argument("--out", type=Path, default=Path("runs/slake-optimized100-comparison.json"))
    p.add_argument("--acknowledge-interrupted", action="store_true")
    p.add_argument("--allow-partial", action="store_true")
    a = p.parse_args()
    if a.command in {"prepare", "eval", "compare"} and not a.evaluation_lock:
        p.error("--evaluation-lock must point to the controlled NAS evaluation identity")
    if a.command == "prepare":
        prepare(a.dataset, a.lock, a.evaluation_lock)
    elif a.command == "verify":
        verify(a.dataset, a.lock)
    elif a.command in {"smoke", "run"}:
        if len(a.alias) != 1:
            p.error("exactly one --alias is required")
        if a.command == "smoke":
            smoke(a.dataset, a.lock, a.root, a.config, a.alias[0])
        else:
            run(a.dataset, a.lock, a.root, a.config, a.alias[0],
                acknowledge_interrupted=a.acknowledge_interrupted)
    else:
        if not a.alias:
            p.error("--alias is required")
        compare(a.dataset, a.lock, a.evaluation_lock, a.root, a.alias, a.out, allow_partial=a.allow_partial)


if __name__ == "__main__":
    main()
