"""Select independent dimensions and save a new assessment without changing a run."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ..decisions import output_metrics
from ..recorder import write_json
from ..trajectory import TrajectoryReader
from .answer import AnswerEvaluation
from .confidence import ConfidenceEvaluation
from .grounding import GroundingEvaluation
from .schemas import EvaluationConfig

DIMENSIONS = {"answer": AnswerEvaluation, "grounding": GroundingEvaluation,
              "confidence": ConfidenceEvaluation}


def evaluate_run(run_dir: Path, config: EvaluationConfig, *, dimension: str = "all",
                 model_config: Path = Path("ama.json"), timeout: float = 60, judge_model=None) -> Path:
    """An explicit dimension requests only that dimension. 'all' honors enabled flags."""
    reader = TrajectoryReader(run_dir)
    manifest = reader.manifest
    selected = ([name for name in DIMENSIONS if getattr(config, name).enabled]
                if dimension == "all" else [dimension])
    if not selected or set(selected) - DIMENSIONS.keys():
        raise ValueError("select at least one supported evaluation dimension")
    trajectories = reader.read()
    evaluation_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    out = Path(run_dir) / "evaluations" / evaluation_id
    snapshot = {"dimension": dimension, "config": config.model_dump(mode="json")}
    report = {"run_id": manifest["run_id"], "evaluation_id": evaluation_id,
              "model": manifest["model"], "dimensions": {}}
    results = []
    for name in selected:
        implementation = DIMENSIONS[name]
        if name == "answer":
            evaluation = implementation.from_run(manifest, config.answer, model_config, timeout,
                                                 judge_model=judge_model)
            snapshot["judge"] = evaluation.judge_identity()
        else:
            evaluation = implementation()
        try:
            rows = [r for trajectory in trajectories for r in evaluation.evaluate(trajectory)]
        except NotImplementedError:
            report["dimensions"][name] = {"status": "not_implemented"}
            continue
        results.extend(rows)
        status = "incomplete" if any(r.score is None for r in rows) else "completed"
        groups = defaultdict(list)
        for row in rows:
            groups[row.evaluator].append(row)
        report["dimensions"][name] = {
            "status": status,
            "aggregate": {key: evaluation.summarize(group) for key, group in groups.items()},
        }

    if "answer" in selected:
        protocol_rows = []
        for trajectory in trajectories:
            decisions = {d.turn_id: d for d in trajectory.decisions}
            for obs, row in trajectory.metadata["observations"].items():
                protocol_rows.append({**row, "decision": decisions.get(obs)})
        report["output_quality"] = output_metrics(protocol_rows, manifest.get("output_contract_version"))
    complete = all(row["status"] == "completed" for row in report["dimensions"].values())
    report["status"] = "completed" if complete else "incomplete"
    out.mkdir(mode=0o700, parents=True)
    write_json(out / "config.json", snapshot)
    with (out / "results.jsonl").open("x", encoding="utf-8") as stream:
        for result in results:
            stream.write(result.model_dump_json() + "\n")
    write_json(out / "metrics.json", report)
    return out
