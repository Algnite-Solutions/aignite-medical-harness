"""Offline command for AMA Grounding review."""

import argparse
import json
import os
from pathlib import Path
import sys

from ..recorder import write_json
from .grounding import evaluate


def review_after_run(run, *, termination):
    """Persist an automatic review or replay in the same directory as the evidence ledger."""
    from .grounding_codex import CodexCliModel

    folder = run / "grounding"
    host = os.environ.get("AMA_GROUNDING_SSH_HOST")
    model, error = None, None
    reviewable = termination in {"completed", "completed_with_errors"}
    if reviewable and host:
        try:
            model = CodexCliModel(timeout=180, log=folder / "judge-calls.jsonl", purpose="judge", ssh_host=host)
        except (OSError, ValueError) as exc:
            error = str(exc)
    result = evaluate(run, model=model, capture=model is not None)
    if model is not None:
        result["review_status"] = "incomplete" if result["judge_requests"]["invalid"] else "reviewed"
        result["judge_config"] = model.config
    elif error is not None:
        result.update(review_status="judge_unavailable", review_error=error)
    else:
        reason = "ssh_not_configured" if reviewable else "run_not_completed"
        result.update(review_status="replay_only", review_reason=reason)
    output = folder / "review.json"
    write_json(output, result)
    return output, result["review_status"], error


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ama grounding-eval", description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--episode", action="append", default=[])
    parser.add_argument("--source-root", type=Path)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--model", help="judge model alias. Omit for evidence replay only")
    backend.add_argument("--codex-ssh", action="store_true", help="use the Codex CLI at AMA_GROUNDING_SSH_HOST")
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
        elif args.codex_ssh:
            from ..cli import _load_dotenv
            from .grounding_codex import CodexCliModel

            _load_dotenv()
            host = os.environ.get("AMA_GROUNDING_SSH_HOST")
            if not host:
                raise ValueError("set AMA_GROUNDING_SSH_HOST to an authorized SSH host or alias")
            model = CodexCliModel(timeout=args.timeout, log=args.run / "grounding" / "judge-calls.jsonl",
                                 purpose="judge", ssh_host=host)
        result = evaluate(args.run, model=model, episodes=args.episode, source_root=args.source_root,
                          capture=args.include_judge_io)
        if args.out:
            write_json(args.out, result)
        print(json.dumps(result["aggregate"] if args.out else result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
