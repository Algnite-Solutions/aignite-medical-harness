"""VQA-RAD batch retry, recovery and native-run assembly."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ama.cli import _eval_run
from ama.model import Model, ModelError
from ama.recorder import write_json

FROZEN_TERMINATIONS = {"completed", "invalid_decision", "call_limit"}

def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def _frozen_attempt(attempt):
    return (attempt["termination"] in FROZEN_TERMINATIONS or
            attempt["termination"] == "api_error" and attempt["error_kind"] is None)

def _retryable(exc: ModelError) -> bool:
    return exc.retryable


class RetryingModel:
    """Retry only transient transport errors; a received answer is never revised."""

    request_delay: float = 0
    max_attempts: int = 3
    retry_log: Path
    last_error_kind: str | None = None

    def __init__(self, transport):
        self.transport = transport
        self.last_error_kind = None

    @classmethod
    def from_config(cls, name, config_path, timeout=60):
        return cls(Model.from_config(name, config_path, timeout=timeout))

    def __getattr__(self, name):
        return getattr(self.transport, name)

    def complete(self, history: list[dict[str, Any]], tools=None) -> dict:
        self.last_error_kind = None
        for attempt in range(self.max_attempts):
            if self.request_delay:
                time.sleep(self.request_delay)
            try:
                reply = self.transport.complete(history, tools)
                self.last_error_kind = None
                return reply
            except ModelError as exc:
                metadata = self.transport.last_response_metadata or {}
                if metadata.get("status") in {"completed", "incomplete", "failed"}:
                    # A returned Responses result is frozen even without a final answer.
                    self.last_error_kind = None
                    raise
                transient = _retryable(exc)
                self.last_error_kind = "transport" if transient else "permanent_api"
                if not transient:
                    raise
                retry_after = (exc.rate_limit_headers or {}).get("retry-after")
                try:
                    requested_wait = max(0, min(float(retry_after), 60)) if retry_after else None
                except ValueError:
                    requested_wait = None
                wait = requested_wait if requested_wait is not None else min(2 ** attempt, 30)
                with self.retry_log.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"attempt": attempt + 1, "http_status": exc.http_status,
                                             "wait_seconds": wait if attempt + 1 < self.max_attempts else 0,
                                             "connection_error": exc.transport_error is not None}) + "\n")
                if attempt + 1 == self.max_attempts:
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")


def _one_decision(run: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in (run / "decisions.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"expected one recorded Turn: {run}")
    return rows[0]


def _recover_shards(out: Path, batch: dict[str, Any]) -> None:
    """Attach persisted one-case runs left outside batch.json by a crash."""
    shards = out / "shards"
    if not shards.is_dir():
        return
    known = {attempt["run"] for attempts in batch["attempts"].values()
             for attempt in attempts}
    changed = False
    for run in sorted((path for path in shards.iterdir() if path.is_dir()),
                      key=lambda path: (path.stat().st_mtime_ns, path.name)):
        if str(run) in known:
            continue
        manifest_path, decisions_path = run / "manifest.json", run / "decisions.jsonl"
        if not manifest_path.is_file():
            raise ValueError(f"orphan shard has no manifest: {run}")
        manifest = _read(manifest_path)
        ids = manifest.get("episode_ids")
        if not isinstance(ids, list) or len(ids) != 1 or ids[0] not in batch["episode_ids"] or \
                manifest.get("dataset_dir") != batch["dataset_dir"] or \
                manifest.get("model") != batch["model"] or \
                manifest.get("model_config") != batch["model_config"] or \
                manifest.get("timeout") != batch["timeout"] or \
                manifest.get("max_calls") != batch["max_calls"] or \
                manifest.get("expected_turns") != {ids[0]: ["t1"]} or \
                manifest.get("output_contract_version") != 2 or \
                manifest.get("mode") != "run" or manifest.get("tools") is not None:
            raise ValueError(f"orphan shard does not match batch settings: {run}")
        episode_id = ids[0]
        if not decisions_path.is_file() or not decisions_path.stat().st_size:
            raise ValueError(f"orphan shard has no Decision; inspect before retrying: {run}")
        row = _one_decision(run)
        if row["episode_id"] != episode_id or row["turn_id"] != "t1":
            raise ValueError(f"orphan shard Decision does not match Episode: {run}")
        history = _read(run / "messages.json").get(episode_id)
        if not isinstance(history, list) or len(history) < 2:
            raise ValueError(f"orphan shard has incomplete message history: {run}")
        returned_message = len(history) > 2
        if row["termination"] in FROZEN_TERMINATIONS or returned_message:
            kind = None
        elif row["termination"] == "api_error":
            diagnostics = [json.loads(line) for line in (run / "diagnostics.jsonl").read_text(
                encoding="utf-8").splitlines() if line.strip()]
            calls = [entry for entry in diagnostics if entry.get("kind") == "model_call"]
            http_status = calls[-1].get("http_status") if calls else None
            call = calls[-1] if calls else {}
            metadata = call.get("response_metadata") or {}
            if metadata.get("status") in {"completed", "incomplete", "failed"}:
                kind = None
            else:
                transient = (http_status in {408, 409, 429} or
                             http_status is not None and 500 <= http_status < 600 or
                             "connection failed:" in (row.get("error") or ""))
                kind = "transport" if transient else "permanent_api"
        else:
            kind = "runner_error"
        previous = batch["attempts"].get(episode_id, [])
        if any(_frozen_attempt(attempt) for attempt in previous):
            raise ValueError(f"orphan shard follows an already frozen answer: {run}")
        attempt = {"run": str(run), "termination": row["termination"], "error_kind": kind}
        batch["attempts"].setdefault(episode_id, []).append(attempt)
        batch["runs"][episode_id] = str(run)
        changed = True
    if changed:
        write_json(out / "batch.json", batch)


def merge_batch(root: Path, batch: dict) -> Path:
    """Create a standard run from saved one-case runs; never edit the originals."""
    ids = batch["episode_ids"]
    paths = {case_id: Path(batch["runs"][case_id]) for case_id in ids}
    rows = [_one_decision(paths[case_id]) for case_id in ids]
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
