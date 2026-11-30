"""Offline command for AMA Grounding review."""

import argparse
import json
from pathlib import Path
import sys

from ..recorder import write_json
from .grounding import evaluate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ama grounding-eval", description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episode", action="append", default=[])
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--model", help="judge model alias. Omit for evidence replay only")
    parser.add_argument("--config", type=Path, default=Path("ama.json"))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--include-judge-io", action="store_true", help="retain judge text inputs and responses")
    args = parser.parse_args(argv)
    try:
        model = None
        if args.model:
            from ..cli import _load_dotenv
            from ..model import Model

            _load_dotenv()
            model = Model.from_config(args.model, args.config, timeout=args.timeout)
        result = evaluate(args.run, model=model, episodes=args.episode, source_root=args.source_root,
                          capture=args.include_judge_io)
        if args.out:
            write_json(args.out, result)
        print(json.dumps(result["aggregate"] if args.out else result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
