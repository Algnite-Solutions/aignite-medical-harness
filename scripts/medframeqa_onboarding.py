"""Explicit 200-question onboarding experiment using AMA's native run/eval.

The onboarding dataset is a named test subset, not the catalog's sample100 or
original full test. Pilot outputs are reused; no requests are automatically retried.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from ama.cli import _load_dotenv
from ama.data import load_dataset, validate_dataset
from ama.importers.medframeqa import cohort_identity, freeze_cohort
from ama.regression.inputs import digest as _sha_file
from ama.recorder import write_json as _write_json
from ama.model import Model
from ama.regression.inputs import BASE_FILES
from ama.regression.prepare import prepare_bundle
from ama.regression.reporting import scorer_identity
from ama.runner import execute
from scripts.medframeqa_batch import merge_batch


def read(path):
    return json.loads(Path(path).read_text())


def prepare(source: Path, root: Path, *, count=200):
    source, root = source.resolve(), root.resolve()
    if root.exists():
        raise FileExistsError(root)
    errors = validate_dataset(source)
    if errors:
        raise ValueError(errors)
    ds = load_dataset(source, with_targets=True)
    candidates = sorted(ds.info.splits['test'])
    if len(set(candidates)) != len(candidates) or not 0 < count <= len(candidates):
        raise ValueError('invalid count or candidate pool')
    ids = candidates[:count]
    root.mkdir(parents=True)
    dataset = root / 'dataset'; dataset.mkdir()
    selected = {ep.id: ep for ep in ds.episodes if ep.id in set(ids)}
    for name in ('episodes', 'targets', 'provenance'):
        rows = [json.loads(line) for line in (source / f'{name}.jsonl').read_text().splitlines() if line.strip()]
        by_id = {row['id']: row for row in rows}
        (dataset / f'{name}.jsonl').write_text(''.join(json.dumps(by_id[eid], ensure_ascii=False)+'\n' for eid in ids))
    for name in ('instructions.txt', 'eval.json'):
        shutil.copyfile(source / name, dataset / name)
    _write_json(dataset / 'dataset.json', {'schema': 'ama-dataset', 'name': f'medframeqa-onboarding{count}', 'splits': {'test': ids}})
    artifacts = sorted({ev.file for ep in selected.values() for t in ep.turns for ev in t.evidence if ev.file})
    for name in artifacts:
        dest = dataset / name; dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(source / name, dest)
    origin = {'schema': 'ama-medframeqa-onboarding-v1', 'count': count,
        'source': read(source / 'import_report.json'), 'candidate_ids': candidates,
        'selection': 'ascending SHA256(question_id), first count', 'episode_ids': ids,
        'source_identity': cohort_identity(source), 'scope': 'named onboarding test subset; not official full'}
    _write_json(root / 'source_cohort.json', origin)
    _write_json(dataset / 'import_report.json', {**origin['source'], 'n_imported': count,
        'source_pool_count': len(candidates), 'scope': origin['scope'], 'source_cohort_sha256': _sha_file(root / 'source_cohort.json')})
    freeze_cohort(dataset, root / 'cohort.json', suite='full')
    prepare_bundle(source=dataset, nas_root=root, benchmark='medframeqa', suite='full', source_lock=root / 'cohort.json')
    _write_json(root / 'preparation.json', {'count': count, 'images': len(artifacts),
        'image_count_distribution': {str(n): sum(len(ep.turns[0].evidence)==n for ep in selected.values()) for n in range(2,6)},
        'cohort_sha256': _sha_file(root / 'cohort.json')})
    return origin


def run_model(root: Path, alias: str, config: Path, *, pilot=False, timeout=180):
    if not alias or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-._' for c in alias):
        raise ValueError('unsafe alias')
    from ama.regression.prepare import frozen_selection
    ds, selected, _, _, _ = frozen_selection(root / 'dataset', 'medframeqa', 'full', root / 'cohort.json')
    ids = [ep.id for ep in selected]
    model = Model.from_config(alias, config, timeout=timeout)
    out = root / 'runs' / alias; out.mkdir(parents=True, exist_ok=True)
    with (out / 'process.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = out / 'runtime'
        settings = {'cohort_sha256': _sha_file(root / 'cohort.json'), 'episode_ids': ids,
            'model': alias, 'model_config': model.config, 'timeout': timeout, 'max_calls': 1,
            'output_contract_version': 3, 'automatic_retries': 0,
            'code_sha256': {name: _sha_file(Path(__file__).resolve().parents[1] / name) for name in (
                'scripts/medframeqa.py', 'scripts/medframeqa_onboarding.py', 'scripts/medframeqa_batch.py',
                'scripts/medframeqa_recovery.py', 'src/ama/responses_model.py', 'src/ama/recorder.py', 'src/ama/data.py',
                'src/ama/runner.py', 'src/ama/model.py', 'src/ama/agent.py', 'src/ama/decisions.py')},
            'scorer_identity': scorer_identity(Path('src'))}
        record = out / 'batch.json'
        if record.exists():
            batch = read(record)
            if batch['settings'] != settings:
                raise ValueError('cohort/model/code settings changed; use a new experiment')
        else:
            runtime.mkdir()
            prepared = root / 'processed/ama-evaluation/medframeqa/full/inputs'
            for name in BASE_FILES:
                shutil.copyfile(prepared / name, runtime / name)
            for path in (root / 'dataset/artifacts').rglob('*'):
                if path.is_file():
                    dest = runtime / path.relative_to(root / 'dataset'); dest.parent.mkdir(parents=True, exist_ok=True)
                    os.link(path, dest)
            batch = {'settings': settings, 'episode_ids': ids, 'runs': {}, 'status': 'prepared'}
            _write_json(record, batch)
        if batch['status'] == 'blocked':
            raise ValueError('prior API/pilot failure requires inspection; no automatic retry')
        if any((runtime / name).exists() for name in ('targets.jsonl', 'eval.json')):
            raise ValueError('scoring references remain in inference projection; inspect before resume')
        # Check visible bytes before issuing requests, including image content/order.
        for name in BASE_FILES:
            if _sha_file(runtime / name) != _sha_file(root / 'processed/ama-evaluation/medframeqa/full/inputs' / name):
                raise ValueError('runtime input drift')
        lock = read(root / 'cohort.json')
        for name, sha in lock['source_identity'].items():
            if name.startswith('artifacts/') and _sha_file(runtime / name) != sha:
                raise ValueError('runtime image drift')
        batch['status'] = 'running'; _write_json(record, batch)
        for index, eid in enumerate(ids[:1] if pilot else ids, 1):
            if eid in batch['runs']:
                previous = read(Path(batch['runs'][eid]) / 'manifest.json')
                if previous['termination'] == 'running':
                    raise ValueError('uncertain prior request; inspect manually')
                continue
            case = out / 'cases' / eid
            if case.exists():
                raise ValueError('unrecorded prior request; inspect manually, never regenerate')
            run = execute(runtime, model, episode_ids=[eid], runs_root=case, max_calls=1)
            batch['runs'][eid] = str(run); _write_json(record, batch)
            row = json.loads((run / 'decisions.jsonl').read_text().strip())
            print(f'{alias}: {len(batch["runs"])}/{len(ids)} {row["termination"]}', flush=True)
            if row['termination'] == 'api_error' or (index == 1 and row.get('decision') is None):
                batch['status'] = 'blocked'; _write_json(record, batch)
                return {'model': alias, 'status': 'blocked', 'run': str(run), 'error': row.get('error')}
            time.sleep(1)
        chosen = ids[:1] if pilot else ids
        summary = out / ('pilot-summary' if pilot else 'complete-summary')
        if not summary.exists():
            summary.mkdir()
            try:
                for name in ('targets.jsonl', 'eval.json'):
                    shutil.copyfile(root / 'dataset' / name, runtime / name)
                merge_batch(summary, {'episode_ids': chosen, 'runs': batch['runs']})
            finally:
                for name in ('targets.jsonl', 'eval.json'):
                    (runtime / name).unlink(missing_ok=True)
        batch['status'] = 'pilot_completed' if pilot else 'completed'
        _write_json(record, batch)
        return {'model': alias, 'status': batch['status'], 'metrics': read(summary / 'merged/metrics.json')['scored']['aggregate']}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare','run'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--config', type=Path, default=Path('ama.json'))
    p.add_argument('--env-file', type=Path, default=Path('.env'))
    p.add_argument('--model', action='append', default=[])
    p.add_argument('--pilot', action='store_true')
    p.add_argument('--timeout', type=float, default=180)
    args=p.parse_args()
    if args.command=='prepare':
        if args.source is None: p.error('--source required')
        prepare(args.source,args.root)
    else:
        if not args.model or len(set(args.model)) != len(args.model): p.error('distinct --model aliases required')
        _load_dotenv(args.env_file)
        with ThreadPoolExecutor(max_workers=min(4,len(args.model))) as pool:
            results=list(pool.map(lambda alias: run_model(args.root.resolve(),alias,args.config,pilot=args.pilot,timeout=args.timeout),args.model))
        _write_json(args.root / ('pilot-status.json' if args.pilot else 'experiment-status.json'),results)


if __name__=='__main__': main()
