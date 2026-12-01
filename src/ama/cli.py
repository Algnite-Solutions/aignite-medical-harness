"""CLI wiring: run / chat / eval / dataset validation and importers."""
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


def _eval_run(run_dir: Path, scorer_override=None):
    from .data import load_dataset, validate_dataset
    from .recorder import write_json
    from .scorer import REGISTRY, expected_rows
    from .decisions import output_metrics

    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("mode") == "chat":
        raise ValueError("chat 是探索记录，不生成基准分数；请使用 ama run 后再 eval。")
    if manifest.get("mode") != "run" or "expected_turns" not in manifest:
        raise ValueError("unsupported historical run; regenerate it with ama run")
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
    if arguments and arguments[0] == "evidence":
        from .evidence.lookup import main as evidence_main
        return evidence_main(arguments[1:])
    if arguments and arguments[0] == 'process-eval':
        from .process_eval.cli import main as process_eval_main
        return process_eval_main(arguments[1:])
    if arguments and arguments[0] == "grounding-eval":
        from .process_eval.grounding_cli import main as grounding_eval_main
        return grounding_eval_main(arguments[1:])
    if arguments and arguments[0] == 'regression':
        from .regression.cli import main as regression_main
        return regression_main(arguments[1:])
    if arguments and arguments[0] == 'tools':
        from .remote_tools.cli import main as tools_main
        return tools_main(arguments[1:])
    if arguments and arguments[0] == 'deployment':
        from .deployment import main as deployment_main
        return deployment_main(arguments[1:])
    if arguments and arguments[0] == "validate":
        from .data import resolve_dataset_dir, validate_dataset

        validate = argparse.ArgumentParser(prog="ama validate", description="Validate a dataset offline")
        validate.add_argument("dataset_dir")
        args = validate.parse_args(arguments[1:])
        try:
            folder = resolve_dataset_dir(args.dataset_dir)
            errors = validate_dataset(folder)
            if not (folder / "instructions.txt").is_file():
                errors.append("missing instructions.txt")
            for error in errors:
                print(f"ERROR: {error}", file=sys.stderr)
            if not errors:
                print(f"valid dataset: {folder}")
            return int(bool(errors))
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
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
        command.add_argument("--grounding", action=argparse.BooleanOptionalAction, default=None,
                             help="record claim-level evidence (default for standard serial runs)")
        command.add_argument("--remote-tools", type=Path, help="explicit versioned remote tools client config")
        command.add_argument("--tools", type=Path, help="trusted Python file exporting TOOLS")
        command.add_argument("--max-calls", type=int, default=8, help="model calls per input")
        command.add_argument("--timeout", type=float, default=60, help="seconds per API request")
    evaluate = sub.add_parser("eval", help="separate scoring; reads references only here")
    evaluate.add_argument("run_dir", type=Path)
    evaluate.add_argument("--scorer")
    sub.add_parser("tools", help="versioned remote tools init / check / serve / probe")
    sub.add_parser("deployment", help="explicit isolated tools candidate plan / deploy / status / stop")
    sub.add_parser("regression", help="offline list / check / prepare (see ama regression --help)")
    sub.add_parser("validate", help="validate a dataset offline")
    sub.add_parser("evidence", help="offline claim and evidence lookup")
    sub.add_parser("grounding-eval", help="replay and review recorded claim-level evidence")
    sub.add_parser("process-eval", help="offline process evaluation of grounded runs (see ama process-eval --help)")
    from .importers import register_importers
    importer = sub.add_parser("import")
    register_importers(importer.add_subparsers(dest="import_kind", required=True))
    args = parser.parse_args(argv)
    try:
        if args.command in ("run", "chat"):
            if getattr(args, 'research_display', None) is not None and args.research_config is None:
                raise ValueError('--research-display requires --research-config')
            concurrency = getattr(args, "concurrency", 1)
            max_run_seconds = getattr(args, "max_run_seconds", None)
            recovery_config = getattr(args, "recovery_config", None)
            resume_runs = getattr(args, "resume_run", ())
            grounding = args.grounding if args.grounding is not None else (
                args.command == "run" and concurrency == 1 and max_run_seconds is None
                and recovery_config is None and not resume_runs)
            model = Model.from_config(args.model, args.config, timeout=args.timeout)
            path = execute(args.dataset_dir, model, mode=args.command,
                           episode_ids=[args.episode] if args.command == "chat" else args.episode,
                           split=getattr(args, "split", None), runs_root=args.runs_root,
                           instruction_file=args.instruction_file, tools_path=args.tools, max_calls=args.max_calls,
                           remote_tools=args.remote_tools, concurrency=concurrency, max_run_seconds=max_run_seconds,
                           recovery=json.loads(recovery_config.read_text()) if recovery_config else None,
                           resume_runs=resume_runs, research_config=args.research_config,
                           research_display=getattr(args, 'research_display', None), grounding=grounding)
            manifest = json.loads((path / "manifest.json").read_text())
            print(f"{args.command}: {manifest['termination']} — {path}")
            if args.command == "run":
                if grounding:
                    from .process_eval.grounding_cli import review_after_run

                    report, status, error = review_after_run(path, termination=manifest["termination"])
                    print(f"grounding ({status}): {report}")
                    if error:
                        print(f"Grounding Judge: {error}", file=sys.stderr)
                elif args.grounding is None:
                    print("grounding skipped: this execution mode does not support a grounding ledger", file=sys.stderr)
                print(f"next: ama eval {path}")
            return 0 if manifest["termination"] in {"completed", "quit", "eof"} else 1
        if args.command == "eval":
            return _eval_run(args.run_dir, args.scorer)
        report = args.import_handler(args)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"imported -> {args.out}")
        return 0
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
