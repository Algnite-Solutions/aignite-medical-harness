"""Frozen historical-17 AMA / standalone Codex experiments.

python -m ama.hcc_experiment prepare|run|evaluate --help
The orchestration process never adds an agent engine to AMA. Outcome files are
hashed at preparation and opened as labels only by the independent evaluator.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .data import Decision
from .hcc_dataset import checked_file, prepare_case, validate_decision
from .hcc_score import valid_risk
from .importers.hcc_source import _sha
from .research.config import ResearchConfig
from .research.files import is_appledouble, python_sources
from .research.runtime import docker, preflight

SCHEMA = 'ama-hcc-platform-reproduction-v1'
CONDITIONS = ('target_only', 'paper_code')
PLATFORMS = ('ama', 'codex')
REFERENCE_BUNDLE = 'hcc-author-ablation17-20261105-v2'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def order_cases(ids, platforms=PLATFORMS):
    if not platforms or len(set(platforms)) != len(platforms) or not set(platforms) <= set(PLATFORMS):
        raise ValueError('select unique supported platforms')
    combinations = [('ama', 'target_only'), ('codex', 'target_only'), ('ama', 'paper_code'), ('codex', 'paper_code')]
    combinations = [item for item in combinations if item[0] in platforms]
    result = []
    for index, eid in enumerate(ids):
        offset = index % len(combinations)
        order = combinations[offset:] + combinations[:offset]
        for platform, condition in order:
            result.append({'episode_id': eid, 'platform': platform, 'condition': condition,
                           'key': platform + '--' + condition + '--' + eid})
    return result


def source_files(repo):
    return [*python_sources(repo / 'src/ama', recursive=True),
            *sorted((repo / 'prompts').glob('codex-*')),
            *sorted(p for p in (repo / 'deploy/research-hcc').iterdir() if p.is_file()),
            repo / 'ama.json', repo / 'pyproject.toml']


def historical_run(history, condition, entry):
    """Resolve a recorded run under this archive, independent of its old mount."""
    if not isinstance(entry, str) or condition not in CONDITIONS:
        raise ValueError('invalid historical run index')
    parts = Path(entry).parts
    if len(parts) < 3 or parts[-3:-1] != ('runs', condition) or parts[-1] in ('.', '..'):
        raise ValueError('historical run index must end in runs/condition/run-id')
    runs = Path(history).resolve() / 'runs'
    run = runs / condition / parts[-1]
    if not run.resolve().is_relative_to(runs) or not run.is_dir():
        raise ValueError('historical run missing or outside the supplied archive')
    return run


def prepare(source, history, out, *, image, isolation_receipt=None, cli=None,
            model_config=None, synthetic_smoke=False, ama_model='sol', platforms=PLATFORMS,
            reference_bundle=None):
    source, out = Path(source).resolve(), Path(out).resolve()
    history = Path(history).resolve() if history is not None else None
    repo = Path(__file__).resolve().parents[2]
    platforms = tuple(platforms)
    order_cases([], platforms)  # Validate before creating any export.
    if out.exists():
        raise ValueError('experiment output already exists; use run to continue unstarted cases')
    lock = read_json(source / 'data-lock.json')
    split = read_json(source / 'split-lock.json')
    # References are required for paper_code, independently of historical scoring.
    bundle = Path(reference_bundle).resolve() if reference_bundle is not None else (
        history if history is not None else source.parent / 'history' / REFERENCE_BUNDLE)
    reference_lock = bundle / 'frozen-config.json'
    if not reference_lock.is_file():
        raise ValueError('locked paper_code references missing; use --reference-bundle with references/ and frozen-config.json: ' + str(bundle))
    reference_hashes = read_json(reference_lock).get('reference_hashes')
    if not isinstance(reference_hashes, dict) or not reference_hashes:
        raise ValueError('reference bundle requires nonempty reference_hashes')
    for name in reference_hashes:
        if not name or Path(name).name != name or name.startswith('.'):
            raise ValueError('invalid reference filename')
        checked_file(bundle / 'references', name, reference_hashes)
    historical_config = read_json(history / 'frozen-config.json') if history is not None else None
    ids = split['previous17_ids']
    if len(ids) != 17 or len(set(ids)) != 17 or not set(ids) <= set(lock['validation_ids']):
        raise ValueError('historical17 selection drift')
    if set(lock['research_ids']) & set(lock['validation_ids']):
        raise ValueError('research/validation leakage')
    if lock['data_class'] == 'private':
        if (synthetic_smoke or (history is not None and set(ids) != set(historical_config['episode_ids']))
                or lock['research_count'] != 369 or len(lock['validation_ids']) != 85):
            raise ValueError('private experiment requires original 17 within frozen 85, research 369')
    elif synthetic_smoke:
        ids = ids[:1]
    codex = {'enabled': False}
    if 'codex' in platforms:
        cli = str(Path(cli or '~/.local/bin/codex').expanduser().resolve())
        version = subprocess.run([cli, '--version'], check=True, text=True, capture_output=True, timeout=30).stdout.strip()
        codex = {'enabled': True, 'cli': cli, 'cli_sha256': _sha(Path(cli)), 'version': version,
                 'model': 'gpt-6.1-sol', 'reasoning_effort': 'high', 'web_search': 'live',
                 'service_tier': 'managed_default', 'native_base_instructions': True}
    image_info = json.loads(docker('image', 'inspect', image).stdout)[0]
    image_id = image_info['Id']
    model_config = Path(model_config or repo / 'ama.json').resolve()
    models = read_json(model_config)['models']
    if ama_model not in models:
        raise ValueError('unknown AMA model alias: ' + ama_model)
    selected_model = models[ama_model]
    if 'api_key' in selected_model:
        raise ValueError('use an API key environment variable, not inline credentials')
    if ama_model == 'sol' and (selected_model.get('model') != 'gpt-6.1-sol'
            or selected_model.get('reasoning_effort') != 'high' or selected_model.get('service_tier') != 'default'):
        raise ValueError('AMA requires sol / gpt-6.1-sol / high / default without inline credentials')
    if lock['data_class'] == 'private':
        preflight(ResearchConfig(image=image_id, data_class='private', isolation_receipt=isolation_receipt))
    out.mkdir(mode=0o700, parents=True)
    write_json(out / 'model-config.json', {'models': {ama_model: selected_model}})
    frozen_sources = {}
    for path in source_files(repo):
        relative = path.relative_to(repo)
        dest = out / 'executed-source' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        frozen_sources[str(relative)] = _sha(dest)
    for condition in CONDITIONS:
        for eid in ids:
            prepare_case(source, eid, out / 'prepared' / condition, image=image_id,
                         isolation_receipt=isolation_receipt, condition=condition,
                         references=bundle / 'references' if condition == 'paper_code' else None,
                         reference_hashes=reference_hashes if condition == 'paper_code' else None)
    if synthetic_smoke:
        for condition in CONDITIONS:
            case = out / 'prepared' / condition / 'cases' / ids[0]
            synthetic = ("\nSYNTHETIC ENGINEERING TEST ONLY. These are generated toy patients, not clinical records. "
                         "The target_only test method is risk_730d=min(0.95,max(0.05,Age/100)); "
                         "execute this supplied toy formula, label it as synthetic, and preserve the usual output contract. "
                         "For paper_code, run SNFtool on the supplied synthetic numerical views with an appropriate "
                         "small-sample K, assign the target out of sample, and compute a group or pooled Aalen-Johansen "
                         "recurrence CIF from the synthetic research outcomes. The published panel may have no "
                         "matching toy features; explicitly report that fixture-specific adaptation. "
                         "These calculations test interfaces only and have no clinical validity.\n")
            for name in ('instructions.txt', 'analysis-instructions.txt'):
                path = case / 'inputs' / name
                path.write_text(path.read_text() + synthetic)
            config = read_json(case / 'research.json')
            for item in config['inputs']:
                if item['name'] == 'analysis-instructions.txt':
                    item['sha256'] = _sha(case / 'inputs/analysis-instructions.txt')
            write_json(case / 'research.json', config)
    # Freeze history separately from all model-visible input projections.
    if history is not None and lock['data_class'] == 'private':
        archived_lock = read_json(history / 'predictions-frozen.json')['files']
        index = read_json(history / 'run-index.json')
        for condition in CONDITIONS:
            run = historical_run(history, condition, index[condition])
            for eid in ids:
                for name in ('decision.json', 'summary.json'):
                    path = run / 'cases' / eid / name
                    rel = str(path.relative_to(history / 'runs'))
                    if rel not in archived_lock or _sha(path) != archived_lock[rel]:
                        raise ValueError('historical prediction archive drift: ' + rel)
                    dest = out / 'history' / condition / eid / name
                    dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, dest)
            shutil.copyfile(run / 'metrics.json', out / 'history' / condition / 'original-metrics.json')
        shutil.copyfile(history / 'results-summary.json', out / 'history/original-results-summary.json')
        shutil.copyfile(history / 'frozen-config.json', out / 'history/original-frozen-config.json')
    for path in (out / 'prepared').rglob('*'):
        if path.is_file():
            path.chmod(0o444)
    files = {str(p.relative_to(out)): _sha(p) for p in out.rglob('*') if p.is_file() and not is_appledouble(p)}
    manifest = {'schema': SCHEMA, 'created_at': time.time(), 'endpoint_status': 'audit_pending',
                'data_class': lock['data_class'], 'synthetic_smoke': synthetic_smoke,
                'source': str(source), 'source_files': {name: _sha(source / name) for name in
                    ('data-lock.json', 'split-lock.json', 'targets.jsonl', 'eval.json')},
                'episode_ids': ids, 'research_count': lock['research_count'],
                'validation_count': len(lock['validation_ids']),
                'reference_hashes': reference_hashes,
                'reference_bundle': {'path': str(bundle), 'lock_sha256': _sha(reference_lock)},
                'historical_comparison': history is not None and lock['data_class'] == 'private',
                'image': image, 'image_id': image_id, 'image_architecture': image_info['Architecture'],
                'platforms': list(platforms),
                'ama': {'model_alias': ama_model, 'model': selected_model, 'parent_calls': 8, 'child_calls': 40,
                        'model_timeout': 120, 'web_search': False},
                'codex': codex,
                'budgets': {'memory_mib': 4096, 'cpus': 2, 'exec_calls': 24,
                            'command_seconds': 120, 'case_seconds': 900, 'cleanup_seconds': 30},
                'controller_packages': {p: importlib.metadata.version(p) for p in ('ama', 'pydantic', 'swe-rex', 'aiohttp')},
                'controller_source_sha256': frozen_sources, 'order': order_cases(ids, platforms), 'files': files,
                'failure_policy': 'one attempt per combination; interrupted/failed attempts are never automatically retried',
                'c_index_event': 'recurrence; death before recurrence censored at death',
                'uno_tau': 730, 'uno_reference': 'current fixed research cohort',
                'brier': 'current frozen competing-risk CIF730 IPCW rules'}
    write_json(out / 'experiment.json', manifest)
    (out / 'experiment.sha256').write_text(_sha(out / 'experiment.json') + '\n')
    return {'experiment': str(out), 'patients': len(ids), 'attempts': len(manifest['order']), 'ama_model': ama_model}


def load_frozen(root, *, verify_files=True):
    root = Path(root).resolve()
    if _sha(root / 'experiment.json') != (root / 'experiment.sha256').read_text().strip():
        raise ValueError('experiment manifest changed after freezing')
    manifest = read_json(root / 'experiment.json')
    if manifest.get('schema') != SCHEMA:
        raise ValueError('unsupported experiment')
    if verify_files:
        for name, sha in manifest['files'].items():
            path = root / name
            if path.is_symlink() or _sha(path) != sha:
                raise ValueError('frozen experiment file drift: ' + name)
    return manifest


def collect_artifacts(case, attempt, platform):
    """Accept only a final Decision bound to a successful computation's bytes."""
    case_info = read_json(Path(case) / 'case.json')
    attempt = Path(attempt)
    if platform == 'ama':
        runs = list((attempt / 'native').glob('*/manifest.json'))
        if len(runs) != 1:
            raise ValueError('expected one native AMA run')
        native = runs[0].parent
        rows = jsonl(native / 'decisions.jsonl')
        if len(rows) != 1 or not rows[0].get('decision'):
            raise ValueError('AMA did not return a Decision')
        decision = Decision.model_validate(rows[0]['decision']).model_dump()
        sealed = list((native / 'research').glob('*/sealed/identity.json'))
        if len(sealed) != 1:
            raise ValueError('AMA produced no unique sealed research evidence')
        identity = read_json(sealed[0])
        job = sealed[0].parent.parent
        artifacts = {r['source']: (sealed[0].parent / r['sealed_file'], r['sha256']) for r in identity['artifacts']}
        events = jsonl(job / 'events.jsonl')
        native_manifest = read_json(native / 'manifest.json')
        accounting = native_manifest.get('research', {}).get('accounting', {})
        runtime_summary = {'native_run': str(native), 'accounting': accounting,
                           'model_calls': accounting.get('combined', {}).get('calls'),
                           'usage': accounting.get('combined', {}).get('usage'),
                           'usage_complete': accounting.get('combined', {}).get('usage_complete')}
    else:
        decision = validate_decision(case, attempt / 'decision.json')
        work = attempt / 'sandbox/work'
        artifacts = {p.name: (p, _sha(p)) for p in work.iterdir() if p.is_file() and not p.is_symlink()}
        events = jsonl(attempt / 'sandbox/events.jsonl')
        runtime_summary = {}
    if decision['turn_id'] != 't1' or not isinstance(decision['answer'], dict) or set(decision['answer']) != {'risk_730d'} or not valid_risk(decision['answer']['risk_730d']):
        raise ValueError('missing/invalid final risk')
    required = ['prediction.json', 'analysis_manifest.json', 'literature.json']
    if case_info['condition'] == 'paper_code':
        required.append('cluster_information.json')
    for name in required:
        if name not in artifacts or artifacts[name][0].stat().st_size > 5 * 1024 * 1024:
            raise ValueError('missing or oversized executed artifact: ' + name)
        if _sha(artifacts[name][0]) != artifacts[name][1]:
            raise ValueError('artifact changed after sealing: ' + name)
    successful = [e for e in events if e.get('kind') == 'sandbox_exec' and e.get('exit_code') == 0]
    if not successful:
        raise ValueError('no successful scientific execution')
    for name in ('prediction.json', 'analysis_manifest.json'):
        if successful[-1].get('output_sha256', {}).get(name) != artifacts[name][1]:
            raise ValueError('final artifact is not bound to the last successful execution: ' + name)
    prediction = read_json(artifacts['prediction.json'][0])
    analysis = read_json(artifacts['analysis_manifest.json'][0])
    literature = read_json(artifacts['literature.json'][0])
    if (prediction.get('episode_id') != case_info['episode_id'] or prediction.get('condition') != case_info['condition']
            or not valid_risk(prediction.get('risk_730d')) or prediction['risk_730d'] != decision['answer']['risk_730d']):
        raise ValueError('Decision / executed prediction / patient / condition mismatch')
    if (not isinstance(prediction.get('method'), (str, dict)) or not prediction['method']
            or not isinstance(prediction.get('target_features'), list) or not isinstance(prediction.get('validation'), dict)
            or not isinstance(prediction.get('limitations'), list) or not prediction['limitations']):
        raise ValueError('incomplete prediction method record')
    ids = analysis.get('fit_patient_ids')
    if (not isinstance(ids, list) or any(not isinstance(x, str) for x in ids) or len(ids) != len(set(ids))
            or not set(ids) <= set(case_info['research_ids']) or set(ids) & set(case_info['validation_ids'])
            or analysis.get('analysis_kind') not in ('fit', 'exploration')
            or case_info['condition'] == 'paper_code' and not ids):
        raise ValueError('invalid or unauthorized fitting population')
    if not isinstance(literature, list) or any(not isinstance(r, dict) or not (r.get('url') or r.get('doi')) or not r.get('use') or 'retrieved_at' not in r for r in literature):
        raise ValueError('invalid literature provenance')
    dest = attempt / 'accepted'
    dest.mkdir()
    for name in required:
        shutil.copyfile(artifacts[name][0], dest / name)
    write_json(dest / 'decision.json', decision)
    write_json(dest / 'binding.json', {'episode_id': case_info['episode_id'], 'condition': case_info['condition'],
        'prediction_sha256': artifacts['prediction.json'][1],
        'successful_command': successful[-1]['command_number'],
        'files': {name: _sha(dest / name) for name in [*required, 'decision.json']}})
    return {'risk_730d': prediction['risk_730d'], 'method': prediction['method'], 'fit_count': len(ids),
            'executions': sum(e.get('kind') in ('sandbox_exec', 'sandbox_exec_error') for e in events),
            'successful_executions': len(successful), 'literature_count': len(literature), **runtime_summary}


def execution_accounting(attempt, platform):
    """Keep partial usage and executions even when no valid prediction survives."""
    attempt = Path(attempt)
    events = []
    value = {}
    if platform == 'ama':
        for path in (attempt / 'native').glob('*/manifest.json'):
            accounting = read_json(path).get('research', {}).get('accounting', {})
            combined = accounting.get('combined', {})
            value.update(accounting=accounting, model_calls=combined.get('calls'),
                         usage=combined.get('usage'), usage_complete=combined.get('usage_complete', False))
        for path in (attempt / 'native').glob('*/research/*/events.jsonl'):
            events.extend(jsonl(path))
    else:
        events = jsonl(attempt / 'sandbox/events.jsonl')
        native_events = jsonl(attempt / 'events.jsonl')
        value['native_command_events'] = sum(e.get('type') == 'item.completed' and e.get('item', {}).get('type') == 'command_execution' for e in native_events)
    value['executions'] = sum(e.get('kind') in ('sandbox_exec', 'sandbox_exec_error') for e in events)
    value['successful_executions'] = sum(e.get('kind') == 'sandbox_exec' and e.get('exit_code') == 0 for e in events)
    return value


def ama_worker(case, attempt, model_config, model_alias='sol'):
    from .cli import _load_dotenv
    from .model import Model
    from .runner import execute
    _load_dotenv()
    def interrupted(*unused):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    execute(Path(case) / 'inputs', Model.from_config(model_alias, model_config, timeout=120),
            episode_ids=[read_json(Path(case) / 'case.json')['episode_id']],
            research_config=Path(case) / 'research.json', runs_root=Path(attempt) / 'native', max_calls=8)


def run_ama(case, attempt, root):
    from .hcc_codex import stop_process
    started = time.time()
    ama = read_json(root / 'experiment.json')['ama']
    alias, settings = ama['model_alias'], ama['model']
    env = dict(os.environ, PYTHONPATH=str(root / 'executed-source/src'), PYTHONUNBUFFERED='1')
    argv = [sys.executable, '-m', 'ama.hcc_experiment', '_ama-worker', '--case', str(case),
            '--attempt', str(attempt), '--model-config', str(root / 'model-config.json'), '--model-alias', alias]
    timed_out = False
    with (attempt / 'stdout.txt').open('w') as stdout, (attempt / 'stderr.txt').open('w') as stderr:
        process = subprocess.Popen(argv, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            process.wait(timeout=870)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            stop_process(process, grace=min(20, max(1, 895 - (time.time() - started))))
    if timed_out or process.returncode != 0:
        for path in (attempt / 'native').glob('*/research/*/events.jsonl'):
            for event in jsonl(path):
                if event.get('kind') == 'runtime_identity' and 'container' in event:
                    for key in ('firewall', 'container'):
                        if not event[key].startswith('ama-research-'):
                            raise ValueError('unexpected runtime ownership')
                        docker('rm', '-f', event[key], timeout=3, check=False)
                    docker('network', 'rm', event['network'], timeout=3, check=False)
    return {'platform': 'ama', 'returncode': process.returncode, 'timed_out': timed_out,
            'elapsed_seconds': time.time() - started, 'model': settings['model'],
            'reasoning_effort': settings.get('reasoning_effort'), 'model_alias': alias,
            'service_tier': settings.get('service_tier'),
            'search_event_count': 0, 'search_available': False}


@contextmanager
def batch_lock(root):
    with (Path(root) / 'batch.lock').open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('another batch process is running') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run(root, *, max_new=None):
    root = Path(root).resolve()
    manifest = load_frozen(root)
    if (root / 'predictions-frozen.json').exists():
        raise ValueError('predictions already frozen; run evaluate')
    from .hcc_codex import run_codex
    with batch_lock(root):
        if any(item['platform'] == 'codex' for item in manifest['order']):
            version = subprocess.run([manifest['codex']['cli'], '--version'], check=True, text=True, capture_output=True, timeout=30).stdout.strip()
            if version != manifest['codex']['version'] or _sha(Path(manifest['codex']['cli'])) != manifest['codex']['cli_sha256']:
                raise ValueError('managed CLI changed after configuration freeze')
        new = 0
        for index, item in enumerate(manifest['order']):
            attempt = root / 'attempts' / item['key']
            if attempt.exists():
                if not (attempt / 'status.json').exists():
                    write_json(attempt / 'status.json', {**item, 'status': 'interrupted',
                               'failure': 'previously started attempt has no terminal record; not retried'})
                continue
            if max_new is not None and new >= max_new:
                break
            case = root / 'prepared' / item['condition'] / 'cases' / item['episode_id']
            preflight(ResearchConfig.load(case / 'research.json'))
            attempt.mkdir(parents=True)
            started = time.time()
            write_json(attempt / 'started.json', {**item, 'started_at': started})
            print(json.dumps({'progress': index + 1, 'total': len(manifest['order']), **item, 'status': 'started'}), flush=True)
            summary = {**item, 'status': 'failed', 'started_at': started}
            try:
                if item['platform'] == 'ama':
                    execution = run_ama(case, attempt, root)
                else:
                    execution = run_codex(case, attempt, cli=manifest['codex']['cli'],
                        compatibility=(root / 'executed-source/prompts/codex-ama.md').read_text(),
                        schema=root / 'executed-source/prompts/codex-hcc-decision.schema.json',
                        source_root=root / 'executed-source/src', synthetic_probe=manifest['synthetic_smoke'])
                summary.update(execution)
                if any(e.get('type') == 'search_privacy_violation' for e in execution.get('errors', [])):
                    raise ValueError('patient identifier appeared in a web query')
                if execution['timed_out'] or execution['returncode'] != 0:
                    raise ValueError('platform process failed or timed out')
                summary.update(collect_artifacts(case, attempt, item['platform']))
                summary['status'] = 'completed'
            except KeyboardInterrupt:
                summary.update(status='interrupted', failure='controller interrupted; not retried')
                raise
            except Exception as exc:
                summary['failure'] = type(exc).__name__ + ': ' + str(exc)
            finally:
                summary.update(execution_accounting(attempt, item['platform']))
                summary['finished_at'] = time.time()
                summary.setdefault('elapsed_seconds', summary['finished_at'] - started)
                write_json(attempt / 'status.json', summary)
                # Progress excludes predictions and performance, avoiding feedback.
                print(json.dumps({'progress': index + 1, 'total': len(manifest['order']),
                                  'status': summary['status'], 'failure': summary.get('failure')}), flush=True)
            new += 1
        statuses = [root / 'attempts' / x['key'] / 'status.json' for x in manifest['order']]
        if all(p.exists() for p in statuses):
            files = {}
            for item in manifest['order']:
                attempt = root / 'attempts' / item['key']
                for p in [attempt / 'status.json', *sorted((attempt / 'accepted').glob('*'))]:
                    if p.is_file():
                        files[str(p.relative_to(root))] = _sha(p)
            write_json(root / 'predictions-frozen.json', {'schema': SCHEMA, 'frozen_at': time.time(),
                       'experiment_sha256': _sha(root / 'experiment.json'), 'files': files})
            return {'terminal_attempts': len(statuses), 'predictions_frozen': True}
        return {'terminal_attempts': sum(p.exists() for p in statuses), 'predictions_frozen': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--source', type=Path, required=True)
    prep.add_argument('--history', type=Path,
                      help='optional historical17 archive for baseline comparison; omitted means no historical predictions or scores')
    prep.add_argument('--reference-bundle', type=Path,
                      help='locked paper/code bundle containing references/ and frozen-config.json; defaults to --history, otherwise SOURCE/../history/' + REFERENCE_BUNDLE)
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--image', default='ama-hcc-scientific:20261109')
    prep.add_argument('--isolation-receipt', type=Path)
    prep.add_argument('--cli', type=Path)
    prep.add_argument('--model-config', type=Path)
    prep.add_argument('--ama-model', default='sol', help='configured model alias inherited by the AMA parent and research child')
    prep.add_argument('--platforms', nargs='+', choices=PLATFORMS, default=list(PLATFORMS))
    prep.add_argument('--synthetic-smoke', action='store_true')
    running = commands.add_parser('run')
    running.add_argument('--experiment', type=Path, required=True)
    running.add_argument('--max-new', type=int, help='pause after this many newly started combinations; never retry started cases')
    scoring = commands.add_parser('evaluate')
    scoring.add_argument('--experiment', type=Path, required=True)
    worker = commands.add_parser('_ama-worker', help=argparse.SUPPRESS)
    worker.add_argument('--case', type=Path, required=True)
    worker.add_argument('--attempt', type=Path, required=True)
    worker.add_argument('--model-config', type=Path, required=True)
    worker.add_argument('--model-alias', default='sol')
    args = parser.parse_args(argv)
    if args.command in ('run', 'evaluate'):
        root = args.experiment.resolve()
        load_frozen(root)
        frozen_module = root / 'executed-source/src/ama/hcc_experiment.py'
        if Path(__file__).resolve() != frozen_module:
            env = dict(os.environ, PYTHONPATH=str(root / 'executed-source/src'))
            os.execve(sys.executable, [sys.executable, '-m', 'ama.hcc_experiment', *(argv if argv is not None else sys.argv[1:])], env)
    if args.command == 'prepare':
        result = prepare(args.source, args.history, args.out, image=args.image, isolation_receipt=args.isolation_receipt,
                         cli=args.cli, model_config=args.model_config, synthetic_smoke=args.synthetic_smoke,
                         ama_model=args.ama_model, platforms=args.platforms, reference_bundle=args.reference_bundle)
    elif args.command == 'run':
        if args.max_new is not None and args.max_new < 1:
            parser.error('--max-new must be positive')
        result = run(args.experiment, max_new=args.max_new)
    elif args.command == 'evaluate':
        from .hcc_evaluation import evaluate
        result = evaluate(args.experiment)
    else:
        ama_worker(args.case, args.attempt, args.model_config, args.model_alias)
        return
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
