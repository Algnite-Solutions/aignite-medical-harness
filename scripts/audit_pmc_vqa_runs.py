"""Audit completed PMC-VQA runs locally and emit aggregate results only."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from ama.data import load_dataset
from ama.decisions import normalize_decision
from ama.model import content
from ama.pmc_vqa_score import score_pmc_vqa
from ama.runner import render, run_protocol
from scripts.pmc_vqa import BENCH, SCORER, fingerprint, read, verify_frozen


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def by_episode(rows):
    indexed = {}
    for row in rows:
        eid = row["episode_id"]
        require(row.get("turn_id") == "t1" and eid not in indexed, f"duplicate or unexpected turn: {eid}")
        indexed[eid] = row
    return indexed


def logs(run):
    calls = [r for r in records(run / "diagnostics.jsonl") if r["kind"] == "model_call"]
    return by_episode(records(run / "decisions.jsonl")), by_episode(calls)


def compare_source(run, ids, manifest, merged_decisions, merged_calls, histories, dataset):
    """Cross-check the copies in the merged run without counting the sources twice."""
    campaign = run.parent
    if (run / "sources.json").exists():
        from scripts.pmc_vqa_batch import read_shard

        source = read(run / "sources.json")
        require(source["schema"] == "ama-pmc-vqa-campaign-sources-v1", "unexpected shard index")
        episodes = source["episodes"]
        require(set(episodes) == set(ids), "incomplete shard index")
        settings = read(campaign / "campaign.json")
        require(all(settings[key] == manifest[key] for key in ("model", "model_config", "timeout", "output_protocol")) and
                settings["lock_sha256"] == read(run / "pmc-vqa-cohort.json")["lock_sha256"],
                "campaign model, timeout, protocol or frozen cohort differs")
        require(settings.get("inference_code_sha256") == manifest.get("inference_code_sha256"),
                "campaign inference code fingerprint differs from merged manifest")
        inferred = {}
        for eid in ids:
            entry = episodes[eid]
            shard = (campaign / entry["shard"]).resolve()
            parent = (campaign / "shards" / eid).resolve()
            markers = list(parent.glob("*/request-intent"))
            require(shard.parent == parent and markers == [shard / "request-intent"],
                    f"missing or duplicate request intent for {eid}")
            row, recovery = read_shard(shard, dataset, eid, settings)
            require(entry["recovery"] == recovery and merged_decisions[eid] == row, f"shard decision differs for {eid}")
            require(read(shard / "messages.json").get(eid, []) == histories.get(eid, []), f"shard messages differ for {eid}")
            native_events = records(shard / "diagnostics.jsonl")
            calls = by_episode(e for e in native_events if e["kind"] == "model_call")
            require(set(calls) <= {eid} and calls.get(eid) == merged_calls.get(eid), f"shard call differs for {eid}")
            require(read(shard / "manifest.json")["model_config"] == manifest["model_config"],
                    f"shard model configuration differs for {eid}")
            inferred[eid] = recovery
        return inferred

    if (run / "source_runs.json").exists():
        sources = read(run / "source_runs.json")["source_runs"]
        ordered = []
        for archived in map(Path, sources):
            # The original two-stage archive stores absolute paths. Keep replay portable.
            path = campaign / archived.parent.name / archived.name
            stage = read(path / "manifest.json")
            stage_ids = stage["episode_ids"]
            require(all(stage[key] == manifest[key] for key in ("model", "model_config", "timeout", "output_protocol")),
                    "source stage protocol, timeout or model configuration differs")
            decisions, calls = logs(path)
            messages = read(path / "messages.json")
            require(set(decisions) == set(stage_ids) and set(calls) <= set(stage_ids), "invalid stage coverage")
            for eid in stage_ids:
                require(decisions[eid] == merged_decisions[eid] and calls.get(eid) == merged_calls.get(eid)
                        and messages.get(eid, []) == histories.get(eid, []),
                        f"stage and merged logs differ for {eid}")
            ordered.extend(stage_ids)
        require(ordered == ids, "overlapping, incomplete or reordered stages")
    elif run.name == "merged":
        raise ValueError("missing private sources for merged run")
    return {eid: "none" for eid in ids}


def delivery(call):
    """Only a recorded HTTP response or provider result confirms endpoint receipt."""
    if call is None:
        return "unconfirmed"
    if call.get("http_status"):
        return "http_error_response"
    meta = call.get("response_metadata") or {}
    if meta.get("transport_error"):
        return "unconfirmed"
    if meta.get("response_id") or meta.get("model") or meta.get("finish_reason") or meta.get("status"):
        return "provider_response"
    if isinstance(call.get("usage"), dict) and (call["usage"].get("total_tokens") or 0) > 0:
        return "provider_response"
    return "unconfirmed"


def execution_failure_reason(row, call, recovery):
    """Publish one bounded category per scorer-defined execution failure."""
    termination = row["termination"]
    event = call or {}
    meta = event.get("response_metadata") or {}
    status = event.get("http_status")
    if type(status) is int and 300 <= status <= 599:
        return f"http_{status}"
    transport = event.get("transport_error") or meta.get("transport_error")
    if transport:
        # Native transports record exception class names. Free-form error text
        # may include endpoint details and must never become a public label.
        return {
            "TimeoutError": "transport_timeout",
            "URLError": "transport_url_error",
            "RemoteDisconnected": "transport_remote_disconnected",
            "ConnectionResetError": "transport_connection_reset",
            "ConnectionRefusedError": "transport_connection_refused",
            "SSLError": "transport_tls_error",
        }.get(transport, "transport_other")
    if recovery == "unknown_submission":
        return "intent_only_outcome_unknown" if call is None else "interrupted_without_decision"
    if termination == "api_error":
        if (row.get("error") == "final reply must contain text" and meta.get("text_content_present") is False
                and meta.get("tool_call_count") == 0):
            finish = meta.get("finish_reason")
            if finish in {"length", "stop", "content_filter"}:
                return f"missing_final_text_{finish}"
            return "missing_final_text_other"
        if meta.get("status") in {"incomplete", "failed"}:
            return "response_" + meta["status"]
        return "api_error_other"
    return termination if termination in {"interrupted", "not_executed", "call_limit"} else "execution_error_other"


def check_history(history, episode, dataset, system, recorded_dataset_dir):
    # Check the image path, complete stem, ordered options and absence of extra input.
    turn, = episode.turns
    observed = render(turn, dataset.folder)
    evidence = sorted(e.id for e in turn.evidence)
    observed.append("Currently citeable evidence IDs: " + json.dumps(evidence))
    normalized = content(observed)
    # Validate image bytes at the current mount via verify_frozen. Compare the
    # saved history using the original path string, without opening that mount.
    for part in normalized:
        if part["type"] == "image":
            relative = Path(part["path"]).relative_to(dataset.folder)
            part["path"] = str(recorded_dataset_dir / relative)
    expected = [{"role": "system", "content": system}, {"role": "user", "content": normalized}]
    require(history[:2] == expected, f"recorded model input differs for {episode.id}")


def check_reply(history, row, episode):
    if row["termination"] not in {"completed", "invalid_decision"}:
        return
    require(len(history) == 3 and history[2].get("role") == "assistant", f"missing single reply for {episode.id}")
    turn, = episode.turns
    try:
        decision, validation = normalize_decision(history[2]["content"], turn.id, {e.id for e in turn.evidence}, version=3)
    except ValueError:
        require(row["termination"] == "invalid_decision" and row.get("decision") is None,
                f"unparseable reply recorded as a Decision for {episode.id}")
    else:
        require(row["termination"] == "completed" and row["decision"] == decision
                and row.get("output_validation") == validation, f"saved Decision differs from reply for {episode.id}")


def audit(run, dataset, lock):
    ids = lock["episode_ids"]
    manifest = read(run / "manifest.json")
    system, protocol = run_protocol(dataset, version=3)
    require(manifest["episode_ids"] == ids and manifest["expected_turns"] == {i: ["t1"] for i in ids},
            "run does not cover the frozen cohort in order")
    require(manifest["mode"] == "run" and manifest["max_calls"] == 1 and manifest["termination"] != "running"
            and manifest["output_protocol"] == protocol and not any(manifest.get(k) for k in ("tools", "remote_tools", "research")),
            "run is incomplete or has a different inference protocol")
    require(read(run / "pmc-vqa-cohort.json") == {"lock_sha256": fingerprint(lock)}, "invalid inference cohort receipt")
    config = manifest["model_config"]
    require(bool(config.get("base_url") and config.get("model")), "expected a real endpoint configuration")
    decisions, calls = logs(run)
    require(set(decisions) == set(ids) and set(calls) <= set(ids), "decision or call coverage mismatch")
    histories = read(run / "messages.json")
    recovery = compare_source(run, ids, manifest, decisions, calls, histories, dataset)
    has_intents = (run / "sources.json").exists()
    deliveries, models, statuses, attempts = Counter(), Counter(), Counter(), Counter()
    finishes, invalid_finishes, formats = Counter(), Counter(), Counter()
    request_errors = Counter()
    response_ids = set()
    verified_inputs = intent_only = 0
    for episode in dataset.episodes:
        eid = episode.id
        row, call = decisions[eid], calls.get(eid)
        # A durable intent can survive an interrupted process without a model_call event.
        attempted = int(call is not None or has_intents)
        recorded = int(call is not None or recovery[eid] == "persisted_reply")
        require(row["model_calls"] == recorded and attempted == 1, f"expected exactly one attempt: {eid}")
        if recorded:
            attempts[recorded] += 1
        else:
            # Process death after the intent and before urlopen is possible.
            intent_only += 1
        history = histories.get(eid, [])
        if recovery[eid] == "none" or len(history) >= 2:
            check_history(history, episode, dataset, system, Path(manifest["dataset_dir"]))
            verified_inputs += 1
        check_reply(history, row, episode)
        outcome = delivery(call)
        if outcome == "unconfirmed" and recovery[eid] == "persisted_reply":
            outcome = "persisted_assistant_reply"
        deliveries[outcome] += 1
        if call is not None:
            require(call["message_index"] == 2, f"call was not made on the original observation: {eid}")
            meta = call.get("response_metadata") or {}
            if meta.get("response_id"):
                require(meta["response_id"] not in response_ids, "duplicate provider response ID")
                response_ids.add(meta["response_id"])
            if meta.get("model"):
                models[meta["model"]] += 1
            if call.get("http_status"):
                statuses[str(call["http_status"])] += 1
            if call.get("error"):
                category = "http_error" if call.get("http_status") else (
                    "transport_error" if call.get("transport_error") or meta.get("transport_error") else "model_call_error")
                request_errors[category] += 1
            finish = meta.get("finish_reason") or meta.get("status") or "unreported"
            finishes[finish] += 1
            if row["termination"] == "invalid_decision":
                invalid_finishes[finish] += 1
        formats[(row.get("output_validation") or {}).get("format", "unparsed")] += 1
    scored = score_pmc_vqa(dataset, {eid: [row] for eid, row in decisions.items()})
    failure_reasons = Counter(
        execution_failure_reason(decisions[eid], calls.get(eid), recovery[eid])
        for eid, result in scored["per_episode"].items() if result["execution_failed"]
    )
    saved = read(run / "metrics.json")
    require(saved["model"] == manifest["model"] and saved["run_id"] == manifest["run_id"]
            and saved["scorer"] == SCORER and saved["scored"]["per_episode"] == scored["per_episode"]
            and all(saved["scored"]["aggregate"].get(k) == v for k, v in scored["aggregate"].items()),
            "saved metrics differ from frozen-target replay")
    return {
        "model_alias": manifest["model"], "requested_model": config["model"], "run_id": manifest["run_id"],
        "inference_code_sha256": manifest.get("inference_code_sha256"),
        "returned_model_counts": dict(models), "unreported_model_count": len(ids) - sum(models.values()),
        "questions_by_attempt_count": dict(attempts), "intent_only_unknown_attempt_count": intent_only,
        "verified_image_input_histories": verified_inputs,
        "delivery_evidence": dict(deliveries), "distinct_provider_response_ids": len(response_ids),
        "http_error_counts": dict(statuses), "model_call_error_counts": dict(request_errors),
        "execution_failure_reasons": dict(failure_reasons),
        "finish_reason_counts": dict(finishes),
        "invalid_decision_finish_reasons": dict(invalid_finishes), "output_format_counts": dict(formats),
        "recovery_counts": dict(Counter(recovery.values())), **scored["aggregate"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--run", required=True, action="append", type=Path, help="complete top-level run; repeat per model")
    args = parser.parse_args()
    lock = read(BENCH / "test200.lock.json")
    folder = args.dataset.resolve()
    verify_frozen(folder, lock)
    dataset = load_dataset(folder, with_targets=True)
    models = [audit(run, dataset, lock) for run in args.run]
    require(len({m["model_alias"] for m in models}) == len(models), "repeated model alias")
    print(json.dumps({"cohort": "AMA test200", "questions": len(lock["episode_ids"]), "models": models},
                     indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
