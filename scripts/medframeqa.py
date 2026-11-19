"""MedFrameQA preparation, isolated inference, native evaluation and reporting."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from ama.cli import _eval_run, _load_dotenv
from ama.data import load_dataset, validate_dataset
from ama.importers.medframeqa import cohort_identity, freeze_cohort
from ama.model import Model, content
from ama.recorder import write_json
from ama.regression.inputs import BASE_FILES, artifact_file, digest as _sha_file, input_file, verify_inputs
from ama.regression.prepare import prepare_bundle
from ama.regression.reporting import scorer_identity
from ama.runner import execute, render, run_protocol
from ama.scorer import REGISTRY

_write_json = write_json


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
    _, locked = trusted_inputs(root)
    ids = locked['episode_ids']
    model = Model.from_config(alias, config, timeout=timeout)
    out = root / 'runs' / alias; out.mkdir(parents=True, exist_ok=True)
    with (out / 'process.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        runtime = out / 'runtime'
        settings = {'cohort_sha256': _sha_file(root / 'cohort.json'), 'episode_ids': ids,
            'model': alias, 'model_config': model.config, 'timeout': timeout, 'max_calls': 1,
            'output_contract_version': 3, 'automatic_retries': 0,
            'code_sha256': {name: _sha_file(Path(__file__).resolve().parents[1] / name) for name in (
                'scripts/medframeqa.py',
                'scripts/medframeqa_recovery.py', 'src/ama/responses_model.py', 'src/ama/recorder.py', 'src/ama/data.py',
                'src/ama/runner.py', 'src/ama/model.py', 'src/ama/agent.py', 'src/ama/decisions.py')},
            'scorer_identity': scorer_identity(Path(__file__).resolve().parents[1] / 'src')}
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
        if batch['status'] == 'interrupted':
            raise ValueError('interrupted request requires inspection; use a new experiment root')
        if batch['status'] == 'blocked':
            raise ValueError('prior API/pilot failure requires inspection; no automatic retry')
        if any((runtime / name).exists() for name in ('targets.jsonl', 'eval.json')):
            raise ValueError('scoring references remain in inference projection; inspect before resume')
        verify_runtime(root, runtime)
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
            if read(run / 'manifest.json')['termination'] == 'interrupted':
                batch['status'] = 'interrupted'
                _write_json(record, batch)
                return {'model': alias, 'status': 'interrupted'}
            row = json.loads((run / 'decisions.jsonl').read_text().strip())
            print(f'{alias}: {len(batch["runs"])}/{len(ids)} {row["termination"]}', flush=True)
            if row['termination'] == 'api_error' or (index == 1 and row.get('decision') is None):
                batch['status'] = 'blocked'; _write_json(record, batch)
                return {'model': alias, 'status': 'blocked', 'run': str(run), 'error': row.get('error')}
            try:
                time.sleep(1)
            except KeyboardInterrupt:
                batch['status'] = 'interrupted'
                _write_json(record, batch)
                return {'model': alias, 'status': 'interrupted'}
        chosen = ids[:1] if pilot else ids
        summary = out / ('pilot-summary' if pilot else 'complete-summary')
        if not summary.exists():
            summary.mkdir()
            merge_batch(summary, {'episode_ids': chosen, 'runs': batch['runs']}, dataset_dir=root / 'dataset')
        batch['status'] = 'pilot_completed' if pilot else 'completed'
        _write_json(record, batch)
        return {'model': alias, 'status': batch['status'], 'metrics': read(summary / 'merged/metrics.json')['scored']['aggregate']}


def trusted_inputs(root):
    """Validate prepared inputs against source bytes frozen during preparation.

    This path reads public metadata, cohort hashes and image bytes only.
    Targets, scoring rules and private provenance are never opened here.
    """
    root = Path(root).resolve()
    frozen = read(root / 'cohort.json')
    source = root / 'dataset'
    for name in BASE_FILES:
        if _sha_file(input_file(source, name)) != frozen['source_identity'].get(name):
            raise ValueError('frozen source input drift')
    dataset = load_dataset(source)
    ids = frozen['episode_ids']
    if (not ids or len(set(ids)) != len(ids) or ids != sorted(dataset.info.splits['test'])
            or [ep.id for ep in dataset.episodes] != ids):
        raise ValueError('frozen cohort order differs')
    inputs = root / 'processed/ama-evaluation/medframeqa/full/inputs'
    locked = read(inputs / 'input-lock.json')
    selected = [dataset.select(episode_id=eid)[0] for eid in ids]
    expected_bytes = {
        'dataset.json': (json.dumps({'schema': 'ama-dataset', 'name': dataset.info.name,
                                   'splits': {'full': ids}}, ensure_ascii=False, indent=2) + '\n').encode(),
        'episodes.jsonl': ''.join(json.dumps(ep.model_dump(mode='json', exclude_none=True), ensure_ascii=False) + '\n'
                                  for ep in selected).encode(),
        'instructions.txt': (source / 'instructions.txt').read_bytes(),
    }
    expected_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in expected_bytes.items()}
    artifacts = {ev.file for ep in selected for turn in ep.turns for ev in turn.evidence if ev.file}
    expected_images = {name: frozen['source_identity'][name] for name in artifacts}
    if (locked['files'] != expected_hashes or locked['artifact_files'] != expected_images
            or locked['episode_ids'] != ids or locked['source_lock_sha256'] != _sha_file(root / 'cohort.json')):
        raise ValueError('prepared inputs differ from frozen source')
    verify_inputs(inputs, lock_sha256=_sha_file(inputs / 'input-lock.json'), benchmark='medframeqa',
                  suite='full', version=frozen['version'], scorer='medframeqa_v1', artifact_root=source / 'artifacts')
    return dataset, locked


def verify_runtime(root, runtime):
    _, locked = trusted_inputs(root)
    if {p.name for p in runtime.iterdir()} != BASE_FILES | {'artifacts'}:
        raise ValueError('runtime contains unexpected or evaluator files')
    for name, sha in locked['files'].items():
        if _sha_file(input_file(runtime, name)) != sha:
            raise ValueError('runtime input drift')
    images = {p.relative_to(runtime).as_posix() for p in (runtime / 'artifacts').rglob('*') if p.is_file()}
    if images != set(locked['artifact_files']):
        raise ValueError('runtime image allowlist differs')
    for name, sha in locked['artifact_files'].items():
        if _sha_file(artifact_file(runtime / 'artifacts', name)) != sha:
            raise ValueError('runtime image drift')


def _decision(path: Path) -> dict:
    rows = [json.loads(line) for line in (path / "decisions.jsonl").read_text(
        encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != 1:
        raise ValueError(f"expected one decision: {path}")
    return rows[0]


def merge_batch(root: Path, batch: dict, *, dataset_dir: Path) -> Path:
    """Create a standard run from saved one-case runs; never edit the originals."""
    ids = batch["episode_ids"]
    paths = {case_id: Path(batch["runs"][case_id]) for case_id in ids}
    rows = [_decision(paths[case_id]) for case_id in ids]
    if [row["episode_id"] for row in rows] != ids:
        raise ValueError("case order differs from the selected cohort")
    manifests = [read(paths[case_id] / "manifest.json") for case_id in ids]
    keys = ("mode", "dataset_dir", "model", "model_config", "timeout", "max_calls",
            "tools", "output_contract_version", "log_schema_version")
    if any(any(manifest[key] != manifests[0][key] for key in keys)
           for manifest in manifests[1:]):
        raise ValueError("shard configurations differ")
    merged = root / "merged"
    merged.mkdir(exist_ok=True)
    manifest = dict(manifests[0])
    manifest["dataset_dir"] = str(dataset_dir.resolve())
    manifest.update(run_id=root.name, episode_ids=ids,
                    expected_turns={case_id: ["t1"] for case_id in ids},
                    termination="completed" if all(row["termination"] == "completed" for row in rows)
                    else "completed_with_errors")
    write_json(merged / "manifest.json", manifest)
    histories = {}
    for case_id in ids:
        one = read(paths[case_id] / "messages.json")
        if set(one) != {case_id}:
            raise ValueError(f"wrong message episode in {paths[case_id]}")
        histories[case_id] = one[case_id]
    write_json(merged / "messages.json", histories)
    with (merged / "decisions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (merged / "diagnostics.jsonl").open("w", encoding="utf-8") as stream:
        for case_id in ids:
            stream.write((paths[case_id] / "diagnostics.jsonl").read_text(encoding="utf-8"))
    _eval_run(merged)
    return merged


def snapshot(root: Path):
    root = root.resolve()
    lock = json.loads((root / 'cohort.json').read_text())
    if lock['source_identity'] != cohort_identity(root / 'dataset'):
        raise ValueError('frozen source drift')
    dataset = load_dataset(root / 'dataset', with_targets=True)
    trusted, input_lock = trusted_inputs(root)
    expected = input_lock['episode_ids']
    batches = {p.parent.name: json.loads(p.read_text()) for p in sorted((root / 'runs').glob('*/batch.json'))}
    all_rows, all_histories, checks = {}, {}, {}
    for alias, batch in batches.items():
        if batch['episode_ids'] != expected or batch['settings']['cohort_sha256'] != _sha_file(root / 'cohort.json'):
            raise ValueError('different cohort')
        runtime = root / 'runs' / alias / 'runtime'
        verify_runtime(root, runtime)
        system, _ = run_protocol(trusted)
        rows, histories, calls = {}, {}, 0
        for eid, native in batch['runs'].items():
            path = Path(native)
            manifest = json.loads((path / 'manifest.json').read_text())
            if (manifest['episode_ids'] != [eid] or manifest['max_calls'] != 1
                    or manifest['output_contract_version'] != 3 or manifest['model'] != alias
                    or manifest['model_config'] != batch['settings']['model_config']):
                raise ValueError('native run identity differs')
            if manifest['termination'] == 'running':
                raise ValueError('recorded run not terminal')
            saved = [json.loads(line) for line in (path / 'decisions.jsonl').read_text().splitlines() if line.strip()]
            if len(saved) != 1 or saved[0]['episode_id'] != eid or saved[0]['turn_id'] != 't1':
                raise ValueError('invalid native coverage')
            history = json.loads((path / 'messages.json').read_text())[eid]
            turn = trusted.select(episode_id=eid)[0].turns[0]
            message = render(turn, runtime)
            message.append('Currently citeable evidence IDs: ' + json.dumps(sorted(ev.id for ev in turn.evidence)))
            if history[:2] != [{'role': 'system', 'content': system},
                               {'role': 'user', 'content': content(message)}]:
                raise ValueError('actual system/question/options/image order differs')
            rows[eid] = saved
            histories[eid] = history
            calls += saved[0]['model_calls']
        for name, sha in lock['source_identity'].items():
            if name.startswith('artifacts/') and _sha_file(runtime / name) != sha:
                raise ValueError('model image bytes differ')
        all_rows[alias], all_histories[alias] = rows, histories
        checks[alias] = {'native_coverage': True, 'initial_messages_match': True,
                         'image_bytes_match': True, 'model_calls': calls}
    common = [eid for eid in expected if all(eid in rows for rows in all_rows.values())] if all_rows else []
    def score(ids, rows, histories):
        subset = load_dataset(root / 'dataset', with_targets=True)
        subset.episodes = [subset.select(episode_id=eid)[0] for eid in ids]
        return REGISTRY[dataset.eval_config.scorer](subset, rows, histories=histories)['aggregate']
    models = []
    for alias, rows in all_rows.items():
        ids = [eid for eid in expected if eid in rows]
        models.append({'model': alias, 'batch_status': batches[alias]['status'],
            'completed': len(ids), 'planned': len(expected), 'is_final': len(ids) == len(expected),
            'completed_case_metrics': score(ids, rows, all_histories[alias]),
            'common_case_metrics': score(common, rows, all_histories[alias]),
            'terminations': dict(Counter(row['termination'] for values in rows.values() for row in values)),
            'errors': dict(Counter(row.get('error') for values in rows.values() for row in values if row.get('error'))),
            'audit': checks[alias]})
    return {'schema': 'ama-medframeqa-progress-v1', 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
            'cohort_sha256': _sha_file(root / 'cohort.json'), 'planned_per_model': len(expected),
            'common_completed_count': len(common), 'models': models,
            'caveat': 'Incomplete cases are not included in completed-case interim rates; no final200 score or reproduction rate is claimed. Invalid terminal outputs remain in denominators.'}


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
    prep = commands.add_parser('prepare', help='export and prepare a named fixed onboarding cohort')
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--root', type=Path, required=True)
    prep.add_argument('--count', type=int, default=200)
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
        prepare(args.source, args.root, count=args.count)
    elif args.command == 'report':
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
                result = run_model(args.root.resolve(), alias, args.config, pilot=args.pilot, timeout=args.timeout)
            else:
                from scripts.medframeqa_recovery import finish_model
                result = finish_model(args.root.resolve(), alias, args.config,
                                      max_attempts=args.max_attempts, cooldown=args.cooldown)
            print(json.dumps(result, ensure_ascii=False))
            if result['status'] == 'interrupted':
                return 130
            if result['status'].startswith('blocked'):
                return 1
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
