"""Paired, resumable pilot with and without external medical retrieval."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path

from ama.cli import _eval_run, _load_dotenv
from ama.data import load_dataset
from ama.model import Model, ModelError
from ama.recorder import write_json
from ama.runner import execute
from ama.tools import load_tools



class PacedModel(Model):
    """Space requests and retry only HTTP 429 responses without a generated answer."""
    last_started = 0.0

    def __init__(self, *args, request_interval=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.request_interval = request_interval

    def complete(self, *args, **kwargs):
        for attempt in range(3):
            time.sleep(max(0, self.request_interval - (time.monotonic() - PacedModel.last_started)))
            PacedModel.last_started = time.monotonic()
            try:
                return super().complete(*args, **kwargs)
            except ModelError as exc:
                if exc.http_status != 429 or attempt == 2:
                    raise
                delay = 30 * (attempt + 1)
                print(json.dumps({"event": "http_429_retry", "retry": attempt + 1,
                                  "delay_seconds": delay, "same_messages": True}), flush=True)
                time.sleep(delay)

def retrieval_records(history):
    """Retain requests/results and classify transport outcomes, not clinical value."""
    requests = {c["id"]: c["function"] for m in history for c in m.get("tool_calls", [])}
    records = []
    for message in history:
        if message["role"] != "tool":
            continue
        function = requests[message["tool_call_id"]]
        try:
            result = json.loads(message["content"])
        except ValueError:
            result = {"error": "Non-JSON tool response", "raw": message["content"]}
        error = result.get("error") if isinstance(result, dict) else None
        payload = result.get("results", result) if isinstance(result, dict) else result
        records.append({"name": function["name"], "arguments": function["arguments"],
                        "result": result, "outcome": "error" if error else
                        "empty" if payload == [] else "nonempty"})
    return records


def summarize(progress, ids):
    summary = {}
    for arm in ("baseline", "search"):
        records = [v for k, v in progress.items() if k.endswith("/" + arm)]
        complete = [r for r in records if r["termination"] == "completed"]
        correct = sum(r["metrics"]["diagnosis_accuracy_auto"]["num"] for r in records)
        summary[arm] = {"selected": len(ids), "attempted": len(records), "completed": len(complete),
                        "correct": correct, "accuracy_all_selected": correct / len(ids),
                        "accuracy_completed": (sum(r["metrics"]["diagnosis_accuracy_auto"]["num"]
                                                   for r in complete) / len(complete)) if complete else None,
                        "needs_review": sum(r["metrics"]["needs_review"] for r in records),
                        "cases_using_tools": sum(bool(r["tool_calls"]) for r in records),
                        "tool_calls": dict(sum((Counter(r["tool_calls"]) for r in records), Counter())),
                        "retrieval_outcomes": dict(sum((Counter(r.get("retrieval_outcomes", {}))
                                                        for r in records), Counter())),
                        "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in records), 2),
                        "total_tokens": sum((r.get("usage") or {}).get("total_tokens", 0) for r in records)}
    paired = Counter()
    for case_id in ids:
        rows = [progress.get(f"{case_id}/{arm}") for arm in ("baseline", "search")]
        if not all(r and r["termination"] == "completed" for r in rows):
            continue
        base, search = [bool(r["metrics"]["diagnosis_accuracy_auto"]["num"]) for r in rows]
        paired["both_correct" if base and search else "both_unmatched" if not base and not search
               else "search_only_correct" if search else "baseline_only_correct"] += 1
    summary["paired"] = dict(paired)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen36-dashscope")
    parser.add_argument("--config", type=Path, default=Path("ama.json"))
    parser.add_argument("--tools", type=Path, default=Path("examples/medical_text_tools.py"))
    parser.add_argument("--episode", action="append")
    parser.add_argument("--arms", nargs="+", choices=("baseline", "search"), default=["baseline", "search"])
    parser.add_argument("--reserve-final-call", action="store_true")
    parser.add_argument("--keep-failed-attempts", action="store_true")
    parser.add_argument("--request-interval", type=float, default=0.0)
    args = parser.parse_args()
    if args.request_interval < 0:
        parser.error("request interval must be nonnegative")
    _load_dotenv()
    args.out.mkdir(parents=True, exist_ok=True)
    ids = [ep.id for ep in load_dataset(args.dataset).episodes]
    if args.episode:
        if set(args.episode) - set(ids):
            raise ValueError("unknown requested episode")
        ids = list(dict.fromkeys(args.episode))
    instruction = args.out / "instructions.txt"
    text = (args.dataset / "instructions.txt").read_text() + (
        "\nIf external medical retrieval tools are available, use them when useful to "
        "resolve diagnostic uncertainty or check diagnostic criteria. Query using generic "
        "disease or clinical concepts only; do not send patient identifiers or verbatim "
        "case text to search services. Cite case evidence IDs in the citations field; "
        "external sources may be described in reasoning_summary.\n")
    if args.reserve_final_call:
        text += ("You have at most 8 model calls. Use tools only in the first 7 calls; "
                 "the 8th call is reserved for your final answer with tool use disabled. "
                 "Stop searching earlier when evidence is sufficient; state uncertainty if needed.\n")
    model_config = json.loads(args.config.read_text())["models"][args.model]
    tools_path = args.tools.resolve()
    source_dir = Path(__file__).resolve().parents[1] / "src/ama"
    settings = {"dataset": str(args.dataset.resolve()), "model": args.model,
                "model_config": model_config,
                "episode_ids": ids, "max_calls": 8, "timeout": 120,
                "arms": args.arms, "reserve_final_call": args.reserve_final_call,
                "instruction": text,
                "tools": str(tools_path),
                "source_hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                    [tools_path, source_dir / "medical_tools.py", source_dir / "guideline_retrieval.py",
                     source_dir / "guidelines.json", source_dir / "agent.py",
                     source_dir / "model.py", source_dir / "runner.py", source_dir / "tools.py",
                     args.dataset / "episodes.jsonl"]}}
    config_path = args.out / "settings.json"
    if config_path.exists() and json.loads(config_path.read_text()) != settings:
        raise ValueError("Resume settings differ; choose a fresh output directory")
    write_json(config_path, settings)
    instruction.write_text(text)
    write_json(args.out / "tool-definitions.json", [t.definition() for t in load_tools(tools_path)])
    progress_path = args.out / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    for case_id in ids:
        for arm in dict.fromkeys(args.arms):
            key = f"{case_id}/{arm}"
            if key in progress and (args.keep_failed_attempts or progress[key]["termination"] not in {"api_error", "interrupted"}):
                continue
            started = time.monotonic()
            path = execute(args.dataset, PacedModel(args.model, model_config, timeout=120,
                                                   request_interval=args.request_interval),
                           episode_ids=[case_id], runs_root=args.out / arm,
                           instruction_file=instruction,
                           tools_path=Path(settings["tools"]) if arm == "search" else None,
                           max_calls=8, reserve_final_call=args.reserve_final_call)
            with contextlib.redirect_stdout(io.StringIO()):
                _eval_run(path)
            row = json.loads((path / "decisions.jsonl").read_text().strip())
            histories = json.loads((path / "messages.json").read_text())
            calls = Counter(c["function"]["name"] for m in histories[case_id]
                            for c in m.get("tool_calls", []))
            retrieval = retrieval_records(histories[case_id])
            write_json(path / "retrieval.json", retrieval)
            metrics = json.loads((path / "metrics.json").read_text())["scored"]["aggregate"]
            progress[key] = {"run": str(path), "termination": row["termination"],
                             "error": row["error"], "elapsed_seconds": round(time.monotonic()-started, 2),
                             "model_calls": row["model_calls"], "usage": row["usage"],
                             "tool_calls": dict(calls), "metrics": metrics}
            progress[key]["retrieval_outcomes"] = dict(Counter(r["outcome"] for r in retrieval))
            write_json(progress_path, progress)
            write_json(args.out / "summary.json", summarize(progress, ids))
            print(json.dumps({"case_index": ids.index(case_id) + 1, "total": len(ids),
                              "arm": arm, "termination": row["termination"], "tools": dict(calls)}), flush=True)
            if row["termination"] == "api_error":
                raise SystemExit("Stopped on model API error; inspect progress.json before resuming")


if __name__ == "__main__":
    main()
