"""Evaluate a selection of saved trajectories without modifying the source run."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import threading
import time
from typing import Callable
from uuid import uuid4

from ama.cli import _load_dotenv
from ama.evaluation.grounding import GroundingEvaluation
from ama.evaluation.grounding.export import write_tables
from ama.evaluation.llm_judge import LLMJudge
from ama.evaluation.schemas import EvaluationConfig, GroundingConfig
from ama.model import Model
from ama.recorder import write_json
from ama.trajectory import Trajectory, TrajectoryReader


def run_grounding_eval(
    run_dir: Path,
    *,
    judge_model: str = "dgx-qwen36-judge",
    model_config: Path = Path("ama.json"),
    out_root: Path | None = None,
    concurrency: int = 4,
    timeout: float = 120.0,
    structured_output: bool = False,
    protocol: str = "received_atomic_v0",
    episode_ids: list[str] | None = None,
    limit: int | None = None,
    model_factory: Callable[[], object] | None = None,
) -> Path:
    """Evaluate grounding on saved trajectories in manifest order with thread-safe workers."""
    if concurrency < 1:
        raise ValueError("concurrency must be positive")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    reader = TrajectoryReader(run_dir)
    manifest = reader.manifest
    trajectories = iter(reader)

    if episode_ids is not None:
        wanted = set(episode_ids)
        if len(wanted) != len(episode_ids):
            raise ValueError("duplicate episode_ids")
        unknown = wanted - set(manifest["episode_ids"])
        if unknown:
            raise ValueError(f"unknown episode_ids: {sorted(unknown)}")
        trajectories = (t for t in trajectories if t.episode_id in wanted)
    trajectories = list(islice(trajectories, limit))
    if not trajectories:
        raise ValueError("no trajectories selected")

    grounding_cfg = GroundingConfig(enabled=True, judge_model=judge_model,
                                    protocol=protocol, structured_output=structured_output)
    eval_cfg = EvaluationConfig(grounding=grounding_cfg)

    def build_model():
        if model_factory is not None:
            return model_factory()
        return Model.from_config(judge_model, model_config, timeout=timeout)

    def build_evaluator():
        judge = LLMJudge(build_model(), prompt_key="grounding", max_retries=0)
        return GroundingEvaluation(grounding_cfg, judge=judge)

    primary_eval = build_evaluator()
    judge_snapshot = primary_eval.snapshot()

    started = time.monotonic()
    if concurrency == 1:
        ordered_groups = [primary_eval.evaluate(t) for t in trajectories]
    else:
        local = threading.local()

        def evaluate_one(trajectory: Trajectory) -> list[EvaluationResult]:
            evaluator = getattr(local, "evaluator", None)
            if evaluator is None:
                evaluator = build_evaluator()
                local.evaluator = evaluator
            return evaluator.evaluate(trajectory)

        with ThreadPoolExecutor(max_workers=min(concurrency, len(trajectories))) as pool:
            ordered_groups = list(pool.map(evaluate_one, trajectories))

    elapsed_s = round(time.monotonic() - started, 2)
    rows = [row for group in ordered_groups for row in group]

    evaluation_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    base_out = Path(out_root).expanduser() if out_root is not None else Path(run_dir) / "evaluations"
    out = base_out / evaluation_id
    out.mkdir(mode=0o700, parents=True)

    groups = defaultdict(list)
    for row in rows:
        groups[row.evaluator].append(row)
    status = "incomplete" if any(r.incomplete for r in rows) else "completed"

    snapshot = {
        "dimension": "grounding",
        "config": eval_cfg.model_dump(mode="json"),
        "judges": {"grounding": judge_snapshot},
        "judge": judge_snapshot,
        "selection": {
            "selected_episodes": len(trajectories),
            "episode_ids": [t.episode_id for t in trajectories],
            "total_manifest_episodes": len(manifest["episode_ids"]),
            "concurrency": concurrency,
        },
    }
    report = {
        "run_id": manifest["run_id"],
        "evaluation_id": evaluation_id,
        "model": manifest["model"],
        "selected_episodes": len(trajectories),
        "elapsed_seconds": elapsed_s,
        "status": status,
        "dimensions": {
            "grounding": {
                "status": status,
                "aggregate": {key: primary_eval.summarize(group) for key, group in groups.items()},
            }
        },
    }

    write_json(out / "config.json", snapshot)
    with (out / "results.jsonl").open("x", encoding="utf-8") as stream:
        for result in rows:
            stream.write(result.model_dump_json() + "\n")
    write_tables(out, rows)
    write_json(out / "metrics.json", report)
    return out


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Run 3-class Grounding evaluation on a saved AMA run.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Saved ama run directory")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Optional directory to store evaluation outputs without modifying run-dir")
    parser.add_argument("--judge-model", default="dgx-qwen36-judge", help="Judge alias in ama.json")
    parser.add_argument("--config", type=Path, default=Path("ama.json"), help="Model registry JSON")
    parser.add_argument("--concurrency", type=int, default=4, help="Parallel judge workers")
    parser.add_argument("--timeout", type=float, default=120.0, help="Seconds per judge API call")
    parser.add_argument("--protocol", choices=["received_atomic_v0", "cited_target_v1"],
                        default="received_atomic_v0", help="cited_target_v1 requires --structured-output")
    parser.add_argument("--structured-output", action="store_true",
                        help="Constrain each response with a per-decision JSON schema on compatible chat models")
    parser.add_argument("--episode-id", action="append", dest="episode_ids",
                        help="Evaluate specific episode ID(s); repeatable")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N selected episodes")
    args = parser.parse_args(argv)

    out = run_grounding_eval(
        args.run_dir,
        judge_model=args.judge_model,
        model_config=args.config,
        out_root=args.out_dir,
        concurrency=args.concurrency,
        timeout=args.timeout,
        structured_output=args.structured_output,
        protocol=args.protocol,
        episode_ids=args.episode_ids,
        limit=args.limit,
    )
    report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"metrics: {out / 'metrics.json'}")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
