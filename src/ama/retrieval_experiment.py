"""Small, budgeted off/tool/prefetch comparison using native AMA runs.

Preparation is offline. --execute explicitly permits model inference; the exact
provider destination must match --expected-base-url. Keep all outputs private.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import statistics
import time
from urllib.parse import urlsplit

from .cli import _eval_run, _load_dotenv
from .data import load_dataset
from .model import Model, ModelError
from .recorder import write_json
from .retrieval import load_retrieval_config
from .runner import execute

MODES = ('off', 'tool', 'prefetch')


def request_budget(model_class, state, save, limit):
    class BudgetModel(model_class):
        def complete(self, history, tools=None):
            if state['model_requests'] >= limit:
                raise ModelError('comparison model request budget reached')
            state['model_requests'] += 1
            save()
            return super().complete(history, tools)
    return BudgetModel


def prepare(args):
    config = json.loads(args.config.read_text())['models'][args.model]
    expected = args.expected_base_url.rstrip('/')
    url = urlsplit(expected)
    if (url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment
            or config['base_url'].rstrip('/') != expected):
        raise ValueError('model endpoint differs from the declared HTTPS destination')
    cohort = json.loads(args.cohort.read_text())['cases']
    if not 1 <= len(cohort) <= 3 or len({case['episode_id'] for case in cohort}) != len(cohort):
        raise ValueError('comparison requires 1 to 3 unique, explicitly selected cases')
    dataset = load_dataset(args.dataset_dir)
    cases = []
    for index, case in enumerate(cohort, 1):
        ep = dataset.select(episode_id=case['episode_id'])[0]
        if len(ep.turns) != 1:
            raise ValueError('comparison requires single-turn image episodes')
        images = [e for e in ep.turns[0].evidence if e.type == 'image' and e.file]
        if len(images) != 1 or images[0].id != case['image_id']:
            raise ValueError('comparison cohort image identity differs')
        path = (dataset.folder / images[0].file).resolve()
        if not path.is_relative_to(dataset.folder.resolve()):
            raise ValueError('cohort image escapes dataset')
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if digest != case['image_sha256']:
            raise ValueError('comparison cohort image bytes differ')
        cases.append({'case': f'case-{index}', **case})
    fixed = load_retrieval_config(args.retrieval_config)
    config = {**config, 'max_tokens': args.max_tokens}
    plan = {'dataset_dir': str(dataset.folder.resolve()), 'model': args.model, 'model_config': config,
            'cases': cases, 'conditions': list(MODES), 'max_model_requests': args.max_requests,
            'max_calls_per_task': args.max_calls, 'decision_retries': args.decision_retries,
            'timeout': args.timeout, 'fixed_arguments': fixed,
            'cohort_sha256': hashlib.sha256(args.cohort.read_bytes()).hexdigest(),
            'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ['retrieval_experiment.py', 'runner.py', 'retrieval.py',
                                           'decisions.py', 'image_search_tools.py']}}
    args.output.mkdir(parents=True, exist_ok=True)
    plan_file = args.output / 'plan.json'
    if plan_file.exists() and json.loads(plan_file.read_text()) != plan:
        raise ValueError('saved comparison plan differs; use a new output directory')
    write_json(plan_file, plan)
    write_json(args.output / 'retrieval.json', fixed)
    return plan


def trace_references(run):
    """Check stored payloads preceded an actually successful model request."""
    history = next(iter(json.loads((run / 'messages.json').read_text()).values()))
    events = [json.loads(line) for line in (run / 'diagnostics.jsonl').read_text().splitlines() if line.strip()]
    sent = [e['message_index'] for e in events if e['kind'] == 'model_call' and not e.get('error')]
    payloads = []
    for index, message in enumerate(history):
        if message['role'] != 'tool':
            continue
        try:
            value, _ = json.JSONDecoder().raw_decode(message['content'])
        except (TypeError, ValueError):
            continue
        if isinstance(value, dict) and 'results' in value and 'error' not in value:
            payloads.append((value, any(n > index for n in sent)))
    for event in events:
        if event['kind'] != 'retrieval_prefetch' or not event['success']:
            continue
        text = event['result']
        indices = [index for index, message in enumerate(history)
                   if isinstance(message.get('content'), list) and any(
                       part.get('type') == 'text' and text in part['text'] for part in message['content'])]
        payloads.append((json.loads(text), any(n > index for index in indices for n in sent)))
    return {'successful_queries': len(payloads),
            'reference_payloads_sent_to_model': sum(was_sent for _, was_sent in payloads),
            'report_payloads_sent_to_model': sum(was_sent and any(row.get('report') for row in p['results'])
                                                 for p, was_sent in payloads),
            'retrieval_server_seconds': sum(p.get('elapsed_seconds', 0) for p, _ in payloads)}


def summarize(state):
    groups = []
    for mode in MODES:
        rows = [row for row in state['tasks'] if row['mode'] == mode]
        if not rows:
            continue
        groups.append({'mode': mode, 'tasks': len(rows),
                       'model_requests': sum(row['model_calls'] for row in rows),
                       'cases_with_retrieval': sum(row['successful_queries'] > 0 for row in rows),
                       'successful_queries': sum(row['successful_queries'] for row in rows),
                       'first_pass_strict': sum(row['first_pass_strict'] for row in rows),
                       'final_strict': sum(row['final_strict'] for row in rows),
                       'valid_decisions': sum(row['valid_decision'] for row in rows),
                       'mean_seconds': round(statistics.mean(row['seconds'] for row in rows), 3),
                       'mean_score_including_invalid_zero': round(statistics.mean(row['score'] for row in rows), 4)})
    return {'phase': state['phase'], 'model_requests': state['model_requests'], 'conditions': groups,
            'clinical_effect_established': False,
            'limitations': '1–3 cases, one generation per condition, lightweight pinned scoring; no clinical significance claim.'}


def run_comparison(args, plan):
    _load_dotenv()
    state_file = args.output / 'status.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {'model_requests': 0, 'tasks': []}
    state['phase'] = 'running'
    def save():
        state['updated_at'] = time.time()
        write_json(state_file, state)
    save()
    budgeted = request_budget(Model, state, save, plan['max_model_requests'])
    for mode in MODES:
        for case in plan['cases']:
            if any(row['mode'] == mode and row['case'] == case['case'] for row in state['tasks']):
                continue
            client = budgeted(plan['model'], plan['model_config'], timeout=plan['timeout'])
            print(json.dumps({'starting': mode, 'case': case['case']}), flush=True)
            started = time.monotonic()
            folder = execute(args.dataset_dir, client, episode_ids=[case['episode_id']],
                             tools_path=args.tools, retrieval_mode=mode,
                             retrieval_config=args.output / 'retrieval.json' if mode != 'off' else None,
                             decision_retries=plan['decision_retries'], max_calls=plan['max_calls_per_task'],
                             runs_root=args.output / 'runs' / mode)
            row, = [json.loads(line) for line in (folder / 'decisions.jsonl').read_text().splitlines() if line.strip()]
            checks = row.get('output_validation') or {}
            final_strict = checks.get('strict_compliance') is True and checks.get('citations') in {'valid', 'empty'}
            attempts = row.get('decision_attempts') or []
            state['tasks'].append({'case': case['case'], 'mode': mode, 'run_dir': str(folder),
                                   'seconds': round(time.monotonic() - started, 3),
                                   'model_calls': row['model_calls'], 'termination': row['termination'],
                                   'valid_decision': row.get('decision') is not None,
                                   'first_pass_strict': attempts[0]['strict_compliance'] if attempts else final_strict,
                                   'final_strict': final_strict, **trace_references(folder)})
            save()
            print(json.dumps({'finished': mode, 'case': case['case'], 'model_requests': state['model_requests'],
                              'termination': row['termination']}), flush=True)
    # References are opened only after all model inference has finished.
    state['phase'] = 'scoring'
    save()
    for row in state['tasks']:
        folder = Path(row['run_dir'])
        with contextlib.redirect_stdout(io.StringIO()):
            _eval_run(folder)
        metrics = json.loads((folder / 'metrics.json').read_text())
        row['score'] = metrics['scored']['aggregate']['case_mean_score']
    state['phase'] = 'complete'
    save()
    result = summarize(state)
    write_json(args.output / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset_dir', type=Path)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--config', type=Path, default=Path('ama.json'))
    parser.add_argument('--expected-base-url', required=True)
    parser.add_argument('--retrieval-config', type=Path, required=True)
    parser.add_argument('--tools', type=Path, default=Path('src/ama/image_search_tools.py'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-requests', type=int, choices=range(1, 19), default=18)
    parser.add_argument('--max-calls', type=int, choices=range(1, 4), default=2)
    parser.add_argument('--decision-retries', type=int, choices=range(3), default=1)
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--timeout', type=float, default=60)
    parser.add_argument('--execute', action='store_true', help='send the selected clinical inputs to the declared provider')
    args = parser.parse_args(argv)
    plan = prepare(args)
    if not args.execute:
        print(json.dumps({'phase': 'prepared', 'tasks': len(plan['cases']) * 3, 'model_requests_sent': 0}))
        return 0
    run_comparison(args, plan)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
