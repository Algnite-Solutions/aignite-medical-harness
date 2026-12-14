"""CLI wiring: run / chat / eval / dataset importers."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .model import Model
from .runner import execute


def _load_dotenv(path=Path(".env")):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
    # Some existing project .env files use the older lowercase name.
    if "dashscope_api" in os.environ:
        os.environ.setdefault("DASHSCOPE_API_KEY", os.environ["dashscope_api"])


def _eval_run(run_dir: Path, scorer_override=None, *, dimension=None, eval_config=None,
              model_config=Path("ama.json"), timeout=60):
    from .data import load_eval_config
    from .evaluation.schemas import EvaluationConfig

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") == "chat":
        raise ValueError("chat 是探索记录，不生成基准分数；请使用 ama run 后再 eval。")
    if manifest.get("mode") != "run" or "expected_turns" not in manifest:
        raise ValueError("unsupported historical run; regenerate it with ama run")
    rules = eval_config or Path(manifest["dataset_dir"]) / "eval.json"
    config = load_eval_config(rules) if eval_config or rules.is_file() else None
    if eval_config and not isinstance(config, EvaluationConfig):
        raise ValueError("--eval-config requires dimension settings")
    if dimension in ("answer", "all") and config is not None and not isinstance(config, EvaluationConfig):
        raise ValueError("--dimension answer/all requires a dimension-based eval.json or --eval-config")
    if isinstance(config, EvaluationConfig) or dimension is not None:
        from .evaluation.dispatch import evaluate_run

        if scorer_override:
            raise ValueError("--scorer applies only to legacy evaluations")
        out = evaluate_run(run_dir, config if isinstance(config, EvaluationConfig) else EvaluationConfig(),
                           dimension=dimension or "all", model_config=model_config, timeout=timeout)
        report = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"metrics: {out / 'metrics.json'}")
        return 0 if report["status"] == "completed" else 1
    return _legacy_eval(run_dir, manifest, scorer_override)


def _legacy_eval(run_dir, manifest, scorer_override):
    from .data import load_dataset, validate_dataset
    from .recorder import write_json
    from .scorer import REGISTRY, expected_rows
    from .decisions import output_metrics

    folder = Path(manifest["dataset_dir"])
    errors = validate_dataset(folder)
    if errors:
        raise ValueError("invalid evaluation dataset: " + "; ".join(errors))
    dataset = load_dataset(folder, with_targets=True)
    dataset.episodes = [dataset.select(episode_id=e)[0] for e in manifest["episode_ids"]]
    if {ep.id: [t.id for t in ep.turns] for ep in dataset.episodes} != manifest["expected_turns"]:
        raise ValueError("expected turns do not match inference manifest")
    decisions = {}
    for line in (run_dir / "decisions.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            decisions.setdefault(row["episode_id"], []).append(row)
    scorer = scorer_override or (dataset.eval_config.scorer if dataset.eval_config else "unscored")
    if scorer not in REGISTRY:
        raise ValueError(f"unknown scorer: {scorer}")
    history_path = run_dir / "messages.json"
    histories = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else None
    result = REGISTRY[scorer](dataset, decisions, histories=histories)
    quality = output_metrics([row for episode in dataset.episodes
                              for row in expected_rows(episode, decisions)],
                             manifest.get("output_contract_version"))
    if result.get("aggregate") is None:
        result["aggregate"] = {}
    result["aggregate"]["output_quality"] = quality
    write_json(run_dir / "metrics.json", {
        "run_id": manifest["run_id"], "model": manifest["model"], "scorer": scorer,
        "scored": result,
    })
    print(json.dumps(result.get("aggregate"), ensure_ascii=False, indent=2))
    print(f"metrics: {run_dir / 'metrics.json'}")
    return 0


def main(argv=None):
    # Regression preflight must not load .env, instantiate models or run tools.
    import sys
    arguments = sys.argv[1:] if argv is None else argv
    if arguments and arguments[0] == 'regression':
        from .regression.cli import main as regression_main
        return regression_main(arguments[1:])
    if arguments and arguments[0] == 'tools':
        from .remote_tools.cli import main as tools_main
        return tools_main(arguments[1:])
    if arguments and arguments[0] == 'deployment':
        from .deployment import main as deployment_main
        return deployment_main(arguments[1:])
    _load_dotenv()
    parser = argparse.ArgumentParser(prog="ama", description="One Agent, dataset runs and exploratory chat")
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("run", "chat"):
        command = sub.add_parser(mode)
        command.add_argument("dataset_dir")
        command.add_argument("--model", required=True, help="alias registered in ama.json")
        command.add_argument("--config", type=Path, default=Path("ama.json"))
        command.add_argument("--episode", action="append" if mode == "run" else "store",
                             required=mode == "chat")
        if mode == "run":
            command.add_argument("--split")
            command.add_argument('--concurrency', type=int, default=1, help='independent episode workers (1–128)')
            command.add_argument('--max-run-seconds', type=float, help='shared wall-time budget; includes every model request')
            command.add_argument('--recovery-config', type=Path, help='explicit bounded serial episode recovery and pacing policy')
            command.add_argument('--resume-run', type=Path, action='append', default=[], help='read-only prior matching recovery run; completed episodes only')
        if mode == 'chat':
            command.add_argument('--research-display', choices=('basic', 'verbose', 'off'), default=None,
                                 help='research progress display (requires --research-config; default basic)')
        command.add_argument("--runs-root", type=Path, default=Path("runs"))
        command.add_argument("--instruction-file", type=Path)
        command.add_argument("--research-config", type=Path, help="optional isolated delegated research config (serial v3 only)")
        command.add_argument("--remote-tools", type=Path, help="explicit versioned remote tools client config")
        command.add_argument("--tools", type=Path, help="trusted Python file exporting TOOLS")
        command.add_argument("--retrieval-mode", choices=["off", "tool", "prefetch"])
        command.add_argument("--retrieval-config", type=Path,
                             help="JSON file fixing image_search dataset, modality and/or top_k")
        command.add_argument("--max-calls", type=int, default=8, help="model calls per input")
        command.add_argument("--timeout", type=float, default=60, help="seconds per API request")
    evaluate = sub.add_parser("eval", help="separate scoring; reads references only here")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("--scorer", help="override a legacy scorer")
    evaluate.add_argument("--dimension", choices=("answer", "grounding", "confidence", "all"),
                          help="select one dimension or all enabled dimensions (default)")
    evaluate.add_argument("--eval-config", type=Path, help="override eval.json for this assessment only")
    evaluate.add_argument("--config", type=Path, default=Path("ama.json"), help="Judge model registry")
    evaluate.add_argument("--timeout", type=float, default=60, help="seconds per Judge request")
    sub.add_parser("tools", help="versioned remote tools init / check / serve / probe")
    sub.add_parser("deployment", help="explicit isolated tools candidate plan / deploy / status / stop")
    sub.add_parser("regression", help="offline list / check / prepare (see ama regression --help)")
    from .importers import register_importers
    importer = sub.add_parser("import")
    register_importers(importer.add_subparsers(dest="import_kind", required=True))
    args = parser.parse_args(argv)
    try:
        if args.command in ("run", "chat"):
            if getattr(args, 'research_display', None) is not None and args.research_config is None:
                raise ValueError('--research-display requires --research-config')
            model = Model.from_config(args.model, args.config, timeout=args.timeout)
            path = execute(args.dataset_dir, model, mode=args.command,
                           episode_ids=[args.episode] if args.command == "chat" else args.episode,
                           split=getattr(args, "split", None), runs_root=args.runs_root,
                           instruction_file=args.instruction_file, tools_path=args.tools, max_calls=args.max_calls,
                           retrieval_config=args.retrieval_config, retrieval_mode=args.retrieval_mode,
                           remote_tools=args.remote_tools, concurrency=getattr(args, 'concurrency', 1),
                           max_run_seconds=getattr(args, 'max_run_seconds', None),
                           recovery=json.loads(args.recovery_config.read_text()) if getattr(args, 'recovery_config', None) else None,
                           resume_runs=getattr(args, 'resume_run', ()), research_config=args.research_config, research_display=getattr(args, 'research_display', None))
            manifest = json.loads((path / "manifest.json").read_text())
            print(f"{args.command}: {manifest['termination']} — {path}")
            if args.command == "run":
                print(f"next: ama eval {path}")
            return 0 if manifest["termination"] in {"completed", "quit", "eof"} else 1
        if args.command == "eval":
            return _eval_run(args.run_dir, args.scorer, dimension=args.dimension,
                             eval_config=args.eval_config, model_config=args.config, timeout=args.timeout)
        report = args.import_handler(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"imported -> {args.out}")
        return 0
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
