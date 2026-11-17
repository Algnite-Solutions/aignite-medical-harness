"""MedFrameQA freeze, cohort preparation, native execution, recovery and reporting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ama.cli import _load_dotenv
from ama.importers.medframeqa import freeze_cohort
from ama.recorder import write_json


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Preserve the original freeze-only invocation used by existing data cards.
    if arguments and arguments[0].startswith('--') and arguments[0] not in {'--help', '-h'}:
        arguments.insert(0, 'freeze')
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    freeze = commands.add_parser('freeze', help='freeze sample100 or the specified full test pool')
    freeze.add_argument('--source', type=Path, required=True)
    freeze.add_argument('--out', type=Path, required=True)
    freeze.add_argument('--suite', choices=['sample', 'full'], required=True)
    prepare = commands.add_parser('prepare', help='export and prepare a named fixed onboarding cohort')
    prepare.add_argument('--source', type=Path, required=True)
    prepare.add_argument('--root', type=Path, required=True)
    prepare.add_argument('--count', type=int, default=200)
    for command in ('run', 'recover'):
        sub = commands.add_parser(command)
        sub.add_argument('--root', type=Path, required=True)
        sub.add_argument('--model', action='append', required=True)
        sub.add_argument('--config', type=Path, required=True)
        sub.add_argument('--env-file', type=Path, default=Path('.env'))
        if command == 'run':
            sub.add_argument('--pilot', action='store_true')
            sub.add_argument('--timeout', type=float, default=180)
        else:
            sub.add_argument('--max-attempts', type=int, default=3)
            sub.add_argument('--cooldown', type=float, default=5)
    report = commands.add_parser('report', help='score saved runs without calling models')
    report.add_argument('--root', type=Path, required=True)
    report.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(arguments)
    if args.command == 'freeze':
        freeze_cohort(args.source, args.out, suite=args.suite)
    elif args.command == 'prepare':
        from scripts.medframeqa_onboarding import prepare
        prepare(args.source, args.root, count=args.count)
    elif args.command == 'report':
        from scripts.medframeqa_results import snapshot
        if args.out.exists():
            raise FileExistsError(args.out)
        write_json(args.out, snapshot(args.root))
    else:
        if len(args.model) != len(set(args.model)):
            parser.error('model aliases must be distinct')
        if args.command == 'recover' and (not 1 <= args.max_attempts <= 10 or args.cooldown <= 0):
            parser.error('require 1–10 attempts and positive cooldown')
        _load_dotenv(args.env_file)
        for alias in args.model:
            if args.command == 'run':
                from scripts.medframeqa_onboarding import run_model
                result = run_model(args.root.resolve(), alias, args.config, pilot=args.pilot, timeout=args.timeout)
            else:
                from scripts.medframeqa_recovery import finish_model
                result = finish_model(args.root.resolve(), alias, args.config,
                                      max_attempts=args.max_attempts, cooldown=args.cooldown)
            print(json.dumps(result, ensure_ascii=False))
            if result['status'].startswith('blocked'):
                return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
