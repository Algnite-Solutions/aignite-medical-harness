"""Resumable native single-call PMC-VQA runs. One durable request intent per episode."""
from __future__ import annotations

import fcntl
import json
import math
import os
import re
import shutil
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from ama.data import load_dataset, validate_visible_files
from ama.decisions import normalize_decision
from ama.model import Model
from ama.recorder import write_json
from ama.runner import execute, run_protocol
from scripts.pmc_vqa import evaluate, fingerprint, read, verify_frozen
from scripts.vqa_rad_batch import merge_batch


@contextmanager
def _exclusive(campaign):
    campaign.mkdir(parents=True, exist_ok=True)
    with (campaign / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _dataset(folder, lock):
    verify_frozen(folder, lock)
    dataset = load_dataset(folder)
    validate_visible_files(dataset)
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", eid) for eid in lock["episode_ids"]):
        raise ValueError("unsafe episode ID in cohort")
    return dataset


def _intent(case):
    intents = list(case.glob("*/request-intent"))
    if len(intents) > 1:
        raise ValueError(f"duplicate submissions: {case.name}")
    return intents[0].parent if intents else None


def _json_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _submit(dataset, case, eid, prototype):
    case.mkdir(parents=True, exist_ok=True)
    previous = set(case.iterdir())
    # Each worker owns the same native transport type and validated options.
    model = type(prototype)(prototype.name, prototype.config, timeout=prototype.timeout)
    original_hook = model._before_request

    def mark_intent():
        original_hook()
        created = set(case.iterdir()) - previous
        if len(created) != 1 or _intent(case) is not None:
            raise ValueError(f"expected a single fresh native run: {eid}")
        leaf = created.pop()
        # The native clients invoke this hook immediately before urlopen, after
        # validating/encoding the payload. Once published, never replay this ID.
        with (leaf / "request-intent").open("xb") as intent:
            os.fsync(intent.fileno())
        fd = os.open(leaf, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    model._before_request = mark_intent
    leaf = execute(dataset.folder, model, episode_ids=[eid], runs_root=case, max_calls=1,
                   concurrency=1, output_contract_version=3, _dataset=dataset)
    if _intent(case) != leaf:
        raise RuntimeError(f"request was never sent: {eid}; inspect the local run before resuming")
    codes = [event.get("http_status") for event in _json_lines(leaf / "diagnostics.jsonl")
             if event["kind"] == "model_call"]
    return next((code for code in codes if code in {401, 402, 403, 429}), None)


def run_batch(folder, lock, campaign, alias, config, *, workers=2, limit=None, timeout=180):
    folder, campaign = folder.resolve(), campaign.resolve()
    dataset = _dataset(folder, lock)
    ids = lock["episode_ids"]
    if not 1 <= workers <= 128 or limit is not None and not 1 <= limit <= len(ids):
        raise ValueError("workers must be 1–128 and limit a positive prefix of the cohort")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive")
    prototype = Model.from_config(alias, config, timeout=timeout)
    settings = {"schema": "ama-pmc-vqa-campaign-v1", "dataset_dir": str(folder),
                "lock_sha256": fingerprint(lock), "output_protocol": run_protocol(dataset, version=3)[1],
                "model": alias, "model_config": prototype.config, "timeout": timeout}
    with _exclusive(campaign):
        receipt = campaign / "campaign.json"
        if receipt.exists():
            if read(receipt) != settings:
                raise ValueError("campaign settings differ; cannot mix model, dataset or protocol")
        elif set(campaign.iterdir()) != {campaign / ".lock"}:
            raise ValueError("nonempty campaign has no settings receipt")
        else:
            write_json(receipt, settings)
        root = campaign / "shards"
        selected = ids[:limit]
        pending = iter(eid for eid in selected if _intent(root / eid) is None)
        stop_status = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            active = set()
            while True:
                while len(active) < workers and stop_status is None:
                    eid = next(pending, None)
                    if eid is None:
                        break
                    active.add(pool.submit(_submit, dataset, root / eid, eid, prototype))
                if not active:
                    break
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    code = future.result()
                    if code is not None:
                        stop_status = code
        attempted = sum(_intent(root / eid) is not None for eid in selected)
        return {"campaign": str(campaign), "selected": len(selected), "attempts_frozen": attempted,
                "remaining_in_prefix": len(selected) - attempted, "stop_http_status": stop_status}


def read_shard(run, dataset, eid, settings):
    """Read the recorded Decision, or recover a saved reply after a process crash."""
    manifest = read(run / "manifest.json")
    if (manifest["episode_ids"] != [eid] or manifest["expected_turns"] != {eid: ["t1"]} or
            manifest["mode"] != "run" or manifest["max_calls"] != 1 or manifest.get("tools") or
            manifest.get("remote_tools") or manifest.get("research") or manifest["output_contract_version"] != 3 or
            any(manifest[key] != settings[key] for key in ("dataset_dir", "model", "model_config", "timeout", "output_protocol"))):
        raise ValueError(f"shard protocol or identity mismatch: {eid}")
    rows = _json_lines(run / "decisions.jsonl")
    if rows:
        if len(rows) != 1 or rows[0]["episode_id"] != eid or rows[0]["turn_id"] != "t1":
            raise ValueError(f"ambiguous saved Decision: {eid}")
        return rows[0], "none"
    history = read(run / "messages.json").get(eid, [])
    calls = [e for e in _json_lines(run / "diagnostics.jsonl") if e["kind"] == "model_call"]
    if len(calls) > 1:
        raise ValueError(f"unexpected multiple model calls: {eid}")
    call = next(iter(calls), {})
    row = {"episode_id": eid, "turn_id": "t1", "termination": "interrupted", "decision": None,
           "error": "request intent persisted; no complete response record", "model_calls": len(calls),
           "usage": call.get("usage"), "duration_ms": call.get("duration_ms", 0), "tool_status": "not_run"}
    if history and history[-1].get("role") == "assistant" and not history[-1].get("tool_calls"):
        reply = history[-1].get("content")
        if isinstance(reply, str):
            turn = dataset.select(episode_id=eid)[0].turns[0]
            try:
                decision, validation = normalize_decision(reply, turn.id, {e.id for e in turn.evidence}, version=3)
                row.update(termination="completed", decision=decision, output_validation=validation, error=None)
            except ValueError as exc:
                row.update(termination="invalid_decision", error=str(exc))
            row["model_calls"] = 1
            return row, "persisted_reply"
    return row, "unknown_submission"


def merge_campaign(folder, lock, campaign):
    folder, campaign = folder.resolve(), campaign.resolve()
    dataset = _dataset(folder, lock)
    with _exclusive(campaign):
        settings = read(campaign / "campaign.json")
        if (settings["dataset_dir"] != str(folder) or settings["lock_sha256"] != fingerprint(lock) or
                settings["output_protocol"] != run_protocol(dataset, version=3)[1]):
            raise ValueError("campaign and frozen dataset differ")
        merged = campaign / "merged"
        if merged.exists():
            return {"run": str(merged), "metrics": evaluate(merged, lock)}
        ids = lock["episode_ids"]
        paths, sources = {}, {}
        with tempfile.TemporaryDirectory(dir=campaign, prefix=".merge-") as name:
            stage = Path(name)
            for eid in ids:
                leaf = _intent(campaign / "shards" / eid)
                if leaf is None:
                    raise ValueError(f"cannot merge unsent episode: {eid}")
                row, recovery = read_shard(leaf, dataset, eid, settings)
                sources[eid] = {"shard": str(leaf.relative_to(campaign)), "recovery": recovery}
                if recovery != "none":
                    # Work on immutable copies. Preserve the partial native run as evidence.
                    recovered = stage / eid
                    shutil.copytree(leaf, recovered)
                    (recovered / "decisions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                    histories = read(recovered / "messages.json")
                    if eid not in histories:
                        write_json(recovered / "messages.json", {eid: []})
                    leaf = recovered
                paths[eid] = str(leaf)
            output = merge_batch(stage, {"episode_ids": ids, "runs": paths})
            manifest = read(output / "manifest.json")
            manifest["run_id"] = campaign.name
            write_json(output / "manifest.json", manifest)
            write_json(output / "pmc-vqa-cohort.json", {"lock_sha256": fingerprint(lock)})
            write_json(output / "sources.json", {"schema": "ama-pmc-vqa-campaign-sources-v1", "episodes": sources})
            metrics = evaluate(output, lock)
            output.rename(merged)
        return {"run": str(merged), "metrics": metrics}
