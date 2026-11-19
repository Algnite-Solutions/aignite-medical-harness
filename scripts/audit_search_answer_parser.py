#!/usr/bin/env python3
"""Replay saved probe responses only; never replace search scores or call a model."""
from dataclasses import asdict
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--old-parser', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    new_path = Path(__file__).resolve().parents[1] / 'search-depth/metrics_v2.py'
    old, new = load(args.old_parser, 'saved_probe_parser'), load(new_path, 'current_probe_parser')
    # Read one fixed prefix of the live append-only trace, omitting a partial line.
    trace_path = args.run / 'trace.jsonl'
    raw = trace_path.read_bytes()
    snapshot = raw[:raw.rfind(b'\n') + 1]
    (args.output / 'trace_snapshot.jsonl').write_bytes(snapshot)
    events = [json.loads(line) for line in snapshot.splitlines()]
    metric = json.loads((args.run / 'report.json').read_text())['metric']
    rows = []
    for event in events:
        if event['kind'] != 'model_response' or event.get('role') != 'metric_probe':
            continue
        message = event['message']
        before = old.parse_sample(message, metric)
        after = new.parse_sample(message, metric)
        rows.append({'sequence': event['sequence'], 'call': event.get('call'), 'label': event['label'],
                     'finish_reason': event.get('finish_reason'), 'content': message.get('content'),
                     'response_sha256': digest(json.dumps(message, sort_keys=True).encode()),
                     'before': asdict(before), 'after': asdict(after),
                     'recovered': bool(before.error and not after.error),
                     'previously_valid_changed': bool(not before.error and (after.error or
                         before.answer != after.answer or before.evidence_sufficiency != after.evidence_sufficiency))})
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'run': str(args.run.resolve()),
               'scope': 'fixed saved probe-response snapshot; extraction only, no metric rescore',
               'metric': metric, 'answer_parser_version': new.ANSWER_PARSER_VERSION,
               'probe_responses': len(rows), 'old_invalid': sum(bool(r['before']['error']) for r in rows),
               'new_invalid': sum(bool(r['after']['error']) for r in rows),
               'recovered': sum(r['recovered'] for r in rows),
               'previously_valid_changed': sum(r['previously_valid_changed'] for r in rows),
               'trace_prefix_bytes': len(snapshot), 'trace_prefix_sha256': digest(snapshot),
               'old_parser_sha256': digest(args.old_parser.read_bytes()),
               'new_parser_sha256': digest(new_path.read_bytes()),
               'source_trace_prefix_preserved': trace_path.read_bytes().startswith(snapshot),
               'new_model_calls': 0, 'original_records_modified': False}
    for name, value in [('summary.json', summary), ('responses.json', rows)]:
        (args.output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    (args.output / 'checksums.json').write_text(json.dumps({p.name: digest(p.read_bytes())
        for p in args.output.iterdir() if p.is_file()}, indent=2) + '\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(summary['previously_valid_changed']) or not summary['source_trace_prefix_preserved'])


if __name__ == '__main__':
    raise SystemExit(main())
