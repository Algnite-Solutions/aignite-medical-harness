"""Run a fixed, balanced cohort with independent repetitions and paired tool arms.

Uses medical_search_pilot.py for each repetition. One child at a time preserves
its per-process NCBI rate limit. Existing clinical answers are never resampled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ama.cli import _load_dotenv
from ama.recorder import write_json

ROOT = Path(__file__).resolve().parents[1]
DISEASES = ('appendicitis', 'cholecystitis', 'diverticulitis', 'pancreatitis')
MODELS = ('qwen36-nothink', 'deepseek-v4-flash')


def balanced_cohort(dataset: Path, per_disease: int = 2) -> list[str]:
    """First N records per disease in existing dataset order, without outcome selection."""
    labels = {r['id']: r['turns']['t1']['answer']['diagnosis'] for r in
              map(json.loads, (dataset / 'targets.jsonl').read_text().splitlines())}
    buckets = {d: [] for d in DISEASES}
    for row in map(json.loads, (dataset / 'episodes.jsonl').read_text().splitlines()):
        disease = labels[row['id']]
        if disease in buckets and len(buckets[disease]) < per_disease:
            buckets[disease].append(row['id'])
    if any(len(ids) != per_disease for ids in buckets.values()):
        raise ValueError('Not enough cases for the balanced cohort')
    return [case for ids in buckets.values() for case in ids]


def aggregate(out: Path, manifest: dict) -> dict:
    """Average all eight independent samples, never best-of-eight/pass@8."""
    report = {'temperature': 1.0, 'repetitions': manifest['repetitions'],
              'episode_ids': manifest['episode_ids'], 'expected_runs': manifest['expected_runs'],
              'attempted': 0, 'completed': 0, 'models': {}}
    for model in manifest['models']:
        samples = []
        for rep in range(1, manifest['repetitions'] + 1):
            p = out / model / f'rep-{rep:02}' / 'progress.json'
            if p.exists():
                samples.extend((rep, key, row) for key, row in json.loads(p.read_text()).items())
        arms = {}
        for arm in ('baseline', 'search'):
            rows = [(rep, key, row) for rep, key, row in samples if key.endswith('/' + arm)]
            expected = len(manifest['episode_ids']) * manifest['repetitions']
            completed = sum(r['termination'] == 'completed' for _, _, r in rows)
            correct = sum(r['metrics']['diagnosis_accuracy_auto']['num']
                          for _, _, r in rows if r['termination'] == 'completed')
            cases = {}
            for case in manifest['episode_ids']:
                own = [r for _, key, r in rows if key == case + '/' + arm]
                ncorrect = sum(r['metrics']['diagnosis_accuracy_auto']['num'] for r in own
                               if r['termination'] == 'completed')
                cases[case] = {'attempted': len(own), 'correct': ncorrect,
                              'avg_at_8': ncorrect / manifest['repetitions']
                              if len(own) == manifest['repetitions'] else None}
            arms[arm] = {'expected': expected, 'attempted': len(rows), 'completed': completed,
                         'failed': len(rows) - completed, 'correct': correct,
                         'avg_at_8': correct / expected if len(rows) == expected else None,
                         'accuracy_observed_completed': correct / completed if completed else None,
                         'cases': cases}
            report['attempted'] += len(rows)
            report['completed'] += completed
        report['models'][model] = arms
    report['finished'] = report['attempted'] == report['expected_runs']
    report['all_completed'] = report['completed'] == report['expected_runs']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--env-file', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'ama.json')
    parser.add_argument("--resume-operational-update", action="store_true")
    args = parser.parse_args()
    _load_dotenv(args.env_file.resolve())
    args.out = args.out.resolve()
    args.dataset = args.dataset.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    ids = balanced_cohort(args.dataset)
    source = json.loads(args.config.read_text())['models']
    configs = {name: dict(source[name], temperature=1.0, max_tokens=8192) for name in MODELS}
    if any(c['api_key_env'] != 'MEDAI_API_KEY' for c in configs.values()):
        raise ValueError('This experiment requires MEDAI_API_KEY for both models')
    if not os.environ.get('MEDAI_API_KEY'):
        raise ValueError('MEDAI_API_KEY is not set')
    paths = [Path(__file__).resolve(), ROOT / 'scripts/medical_search_pilot.py',
             ROOT / 'examples/medical_text_tools.py', args.dataset / 'episodes.jsonl',
             args.dataset / 'targets.jsonl', args.dataset / 'instructions.txt',
             *sorted((ROOT / 'src/ama').glob('*.py')), ROOT / 'src/ama/guidelines.json']
    manifest = {'models': list(MODELS), 'model_configs': configs, 'episode_ids': ids,
                'selection': 'first two per disease in existing dataset order; no outcome selection',
                'dataset': str(args.dataset), 'temperature': 1.0, 'repetitions': 8,
                'arms': ['baseline', 'search'], 'expected_runs': len(ids) * 2 * 2 * 8,
                'max_calls': 8, 'reserve_final_call': True,
                'definition': 'Mean correctness over all eight fresh trajectories per case; failures count as zero and are reported separately. No best-of-eight selection.',
                'source_hashes': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    manifest_path = args.out / 'experiment.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        previous_manifest = json.loads(manifest_path.read_text())
        allowed = {str(ROOT / 'scripts/medical_search_avg8.py'), str(ROOT / 'scripts/medical_search_pilot.py')}
        changed = {p for p in set(previous_manifest['source_hashes']) | set(manifest['source_hashes'])
                   if previous_manifest['source_hashes'].get(p) != manifest['source_hashes'].get(p)}
        before = {k: v for k, v in previous_manifest.items() if k != 'source_hashes'}
        after = {k: v for k, v in manifest.items() if k != 'source_hashes'}
        if not args.resume_operational_update or before != after or not changed <= allowed:
            raise ValueError('Experiment changed: use a new directory rather than mixing protocols')
        with (args.out / 'operational-resumes.jsonl').open('a') as stream:
            stream.write(json.dumps({'previous_manifest': previous_manifest,
                                    'changed_files': sorted(changed), 'request_interval': 12,
                                    'keep_failed_attempts': True,
                                    'reason': 'Preserve HTTP429 failure; pace subsequent requests and retry only 429 transport responses.'}) + '\n')
    write_json(manifest_path, manifest)
    config_path = args.out / 'models.json'
    write_json(config_path, {'models': configs})  # References environment-variable names only.
    state_path = args.out / 'status.json'
    write_json(state_path, {'state': 'running', 'pid': os.getpid(), 'expected_runs': 256})
    environment = dict(os.environ)
    environment['PYTHONPATH'] = str(ROOT / 'src') + os.pathsep + environment.get('PYTHONPATH', '')
    try:
        # Interleave models within repetition; each case/arm has a fresh agent/history.
        for rep in range(1, 9):
            for model in MODELS:
                out = args.out / model / f'rep-{rep:02}'
                out.mkdir(parents=True, exist_ok=True)
                # Deliberately stop for review after API errors, avoiding silent resampling.
                # Keep prior failed sample IDs: continuation must not overwrite/resample them.
                command = [sys.executable, str(ROOT / 'scripts/medical_search_pilot.py'),
                           '--dataset', str(args.dataset), '--out', str(out), '--model', model,
                           '--config', str(config_path), '--tools', str(ROOT / 'examples/medical_text_tools.py'),
                           '--reserve-final-call', '--keep-failed-attempts', '--request-interval', '12']
                for case in ids:
                    command.extend(['--episode', case])
                print(json.dumps({'repetition': rep, 'model': model, 'state': 'starting'}), flush=True)
                with (out / 'console.log').open('a') as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        write_json(args.out / 'summary.json', aggregate(args.out, manifest))
                        time.sleep(5)
                    if process.returncode:
                        raise RuntimeError(f'Child exited {process.returncode}; inspect {out / "console.log"}')
                write_json(args.out / 'summary.json', aggregate(args.out, manifest))
        write_json(state_path, {'state': 'completed', 'pid': os.getpid()})
    except BaseException as exc:
        write_json(args.out / 'summary.json', aggregate(args.out, manifest))
        write_json(state_path, {'state': 'stopped', 'error': str(exc), 'pid': os.getpid()})
        raise


if __name__ == '__main__':
    main()
