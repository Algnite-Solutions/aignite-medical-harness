"""Run public AMA pilot cases through a signed-in Codex CLI, with no API key."""

import argparse
from pathlib import Path

from ama.process_eval.grounding import evaluate
from ama.process_eval.grounding_codex import CodexCliModel
from ama.recorder import write_json
from ama.runner import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--call-log", type=Path, required=True)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run")
    run.add_argument("dataset", type=Path)
    run.add_argument("--episode", action="append", required=True)
    run.add_argument("--max-calls", type=int, default=8)
    run.add_argument("--tools", type=Path)
    run.add_argument("--runs-root", type=Path, required=True)
    judge = subcommands.add_parser("judge")
    judge.add_argument("run_dir", type=Path)
    judge.add_argument("--episode", action="append", required=True)
    judge.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = CodexCliModel(args.codex, timeout=args.timeout, log=args.call_log, purpose=args.command)
    if args.command == "run":
        execute(args.dataset, model, episode_ids=args.episode, tools_path=args.tools,
                runs_root=args.runs_root, grounding=True, max_calls=args.max_calls)
    else:
        write_json(args.out, evaluate(args.run_dir, model=model, episodes=args.episode, capture=True))


if __name__ == "__main__":
    main()
