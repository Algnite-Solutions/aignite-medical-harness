"""Explicit offline projection of a frozen cohort into separate resources.

This module may read evaluator data. It is never imported by input preflight.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil

from ..data import load_dataset, validate_visible_files
from ..importers.mimic_cdm import PATHOLOGIES, load_cases
from ..importers.mimic_cdm_benchmark import INSTRUCTIONS, VARIANTS
from .config import REGISTRY, SAMPLE_LOCKS, CDM_RECONSTRUCTED_VERSION, RegressionError
from .inputs import BASE_FILES, artifact_file, canonical, digest, no_symlinks, read_json, verify_inputs
from .snapshots import prepare_pathvqa, verify_snapshot

PATHVQA_REVISION = '7568940e604f3e911441b1f6c7aedb5f1c2866bd'


def require(condition, category='source_scope_invalid'):
    if not condition:
        raise RegressionError(category)


def frozen_selection(source, benchmark, suite, source_lock, manifest=None, trusted_source_sha256=None):
    spec = REGISTRY[benchmark]
    verified_artifacts = None
    frozen = read_json(source_lock)
    source_sha = digest(source_lock)
    if trusted_source_sha256 is not None:
        require(source_sha == trusted_source_sha256, 'source_lock_drift')
    if suite == 'sample' and benchmark in SAMPLE_LOCKS:
        require(source_sha == SAMPLE_LOCKS[benchmark], 'source_lock_drift')
    ds = load_dataset(source, with_targets=True)
    validate_visible_files(ds)
    require(ds.eval_config is not None and ds.eval_config.scorer == spec.scorer, 'scorer_mismatch')
    require(all(len(v) == len(set(v)) for v in ds.info.splits.values()), 'source_scope_invalid')
    if benchmark == 'mimic-cxr':
        require(manifest is not None, 'manifest_not_configured')
        if suite == 'sample':
            verify_snapshot(source, manifest, frozen)
        else:
            report = read_json(source / 'import_report.json')
            require(frozen.get('source_split') == 'test' and frozen.get('report_mode') == 'findings-only'
                    and frozen.get('sampling') == 'none; all eligible official test studies'
                    and frozen.get('expected_test_studies') == 3269)
            require(report.get('report_mode') == 'findings-only' and report.get('split') == 'test'
                    and report.get('n_imported') == report.get('n_split_studies') == 2138
                    and report.get('n_not_selected_due_limit') == report.get('n_not_selected_due_id_filter') == 0)
            verify_snapshot(source, manifest, {
                'transfer_manifest_sha256': digest(manifest), 'file_count': len(read_json(manifest)['files']),
                'episodes': 2138, 'images': 3506, 'split': 'test', 'scorer': spec.scorer,
                'snapshot': spec.full_version})
        verified_artifacts = {r['path']: r['sha256'] for r in read_json(manifest)['files']
                              if r['path'].startswith('artifacts/')}
        ids = ds.info.splits['test']
    elif benchmark == 'pathvqa':
        if suite == 'sample':
            prepared = prepare_pathvqa(source, source_lock)
            ids = prepared['episode_ids']
            verified_artifacts = prepared['public_identity']['images']
        else:
            report = read_json(source / 'import_report.json')
            require(frozen.get('repository') == report.get('repository') == 'flaviagiammarino/path-vqa'
                    and frozen.get('revision') == report.get('revision') == PATHVQA_REVISION
                    and report.get('strict_release') is True and report.get('limit_per_split') is None
                    and report.get('split_counts') == {'train': 19654, 'validation': 6259, 'test': 6719})
            ids = ds.info.splits['test']
            require(len(ids) == 6719)
    elif benchmark == 'medframeqa':
        from ..importers.medframeqa import cohort_identity
        require(frozen.get('schema') == 'ama-regression-cohort-v1'
                and frozen.get('benchmark') == benchmark and frozen.get('suite') == suite
                and frozen.get('scorer') == spec.scorer and frozen.get('source_split') == 'test'
                and frozen.get('version') == 'test-sha256-order-v1')
        require(frozen.get('source_identity') == cohort_identity(source), 'source_lock_drift')
        pool = sorted(ds.info.splits['test'])
        ids = frozen['episode_ids']
        require(ids == (pool[:100] if suite == 'sample' else pool))
        require(suite != 'sample' or len(ids) == 100)
    elif benchmark == 'medxpertqa-mm':
        from ..importers.medxpertqa_mm import cohort_identity
        require(frozen.get('schema') == 'ama-regression-cohort-v1'
                and frozen.get('benchmark') == benchmark and frozen.get('suite') == suite
                and frozen.get('scorer') == spec.scorer)
        require(frozen.get('source_identity') == cohort_identity(source), 'source_lock_drift')
        ids = frozen['episode_ids']
        require(set(ids) <= set(ds.info.splits['test']))
        if suite == 'full':
            require(ids == ds.info.splits['test'])
    elif benchmark == 'medagentbench':
        from ..importers.medagentbench import SMOKE_IDS
        require(frozen.get('schema') == 'ama-regression-cohort-v1'
                and frozen.get('benchmark') == benchmark and frozen.get('suite') == suite
                and frozen.get('scorer') == spec.scorer)
        ids = frozen['episode_ids']
        expected = list(SMOKE_IDS) if suite == 'sample' else ds.info.splits.get('test', [])
        require(ids == expected and len(ids) == getattr(spec, suite + '_count'))
        require(set(ds.info.splits.get('test', [])) == set(ds.targets), 'targets_incomplete')
        require(ds.info.splits.get('smoke') == list(SMOKE_IDS))
        require(Counter(eid.split('_')[0] for eid in ds.info.splits.get('test', []))
                == {f'task{i}': 30 for i in range(1, 11)})
        # The full patient search universe is independent of the selected tasks.
        from ..importers.medagentbench import make_tools
        make_tools(source, ids[0])
    elif benchmark == 'mimic-cdm':
        require(suite == 'sample', 'full_scope_unregistered')
        require(trusted_source_sha256 is not None, 'original_cohort_identity_required')
        require(frozen.get('protocol') == 'mimic_cdm_open_v1' and frozen.get('per_class') == 25
                and frozen.get('sampling') == 'balanced_random' and frozen.get('seed') == 42
                and frozen.get('excluded_admissions') == 0 and frozen.get('variants') == list(VARIANTS))
        ids = frozen['episode_ids']
        require(len(ids) == len(set(ids)) == 100)
        require(ds.info.name == 'mimic_cdm_open_interactive')
        counts = Counter(ds.targets[e].turns['t1']['answer']['diagnosis'] for e in ids)
        require(set(counts) == set(PATHOLOGIES) and set(counts.values()) == {25})
        require((source / 'instructions.txt').read_text(encoding='utf-8') == INSTRUCTIONS['interactive'])
        tool_data = load_cases(source)
        cases = tool_data['cases']
        require(set(cases) == set(ids), 'tool_data_invalid')
        mapped = {row['itemid'] for row in tool_data['mapping']}
        for eid in ids:
            ep = ds.episode(eid)
            require(eid in cases and ep is not None and len(ep.turns) == 1
                    and len(ep.turns[0].evidence) == 1, 'tool_data_invalid')
            hpi = ep.turns[0].evidence[0]
            require(hpi.id == 'hpi' and hpi.text == cases[eid]['hpi'], 'tool_data_invalid')
            require({row['itemid'] for row in cases[eid]['labs']} <= mapped, 'tool_data_invalid')
    elif benchmark.startswith('agentclinic-'):
        require(suite == 'sample' and frozen.get('version') == spec.sample_version, 'source_scope_invalid')
        require(frozen.get('schema') == 'ama-regression-cohort-v1' and frozen.get('benchmark') == benchmark
                and frozen.get('suite') == suite and frozen.get('scorer') == spec.scorer)
        ids = frozen['episode_ids']
        report = read_json(source / 'import_report.json')
        require(ids == ds.info.splits.get('pilot') == report['pilot_ids']
                and len(ids) == spec.sample_count and frozen.get('source_sha256') == report['source_sha256'],
                'source_scope_invalid')
        from ..importers.agentclinic import ROLE_FILE
        with (source / ROLE_FILE).open(encoding='utf-8') as stream:
            roles = [json.loads(line) for line in stream]
        require(len(roles) == len(ds.episodes) and [row['id'] for row in roles] == [ep.id for ep in ds.episodes],
                'tool_data_invalid')
        require(all(set(row) <= {'id', 'patient', 'exams', 'tests', 'language', 'image'}
                    and all(isinstance(row.get(key), dict) for key in ('patient', 'exams', 'tests')) for row in roles),
                'tool_data_invalid')
        if benchmark == 'agentclinic-nejm':
            from ..importers.agentclinic_variants import IMAGE_MANIFEST
            manifest_images = read_json(source / IMAGE_MANIFEST)
            require({row.get('image') for row in roles} == manifest_images.keys(), 'tool_data_invalid')
            for path, expected in manifest_images.items():
                require(digest(artifact_file(source / 'artifacts', path)) == expected, 'artifact_identity_drift')
    else:
        # Additional registered tasks use an explicitly supplied, reviewed cohort,
        # never a limit, seed or implicit directory selection.
        require(frozen.get('schema') == 'ama-regression-cohort-v1' and frozen.get('benchmark') == benchmark
                and frozen.get('suite') == suite and frozen.get('scorer') == spec.scorer)
        ids = frozen['episode_ids']
    require(ids and len(ids) == len(set(ids)))
    by_id = {ep.id: ep for ep in ds.episodes}
    require(len(by_id) == len(ds.episodes) and set(ids) <= by_id.keys())
    selected = [by_id[eid] for eid in ids]
    require(all(ep.id in ds.targets and set(ds.targets[ep.id].turns) == {t.id for t in ep.turns}
                for ep in selected), 'targets_incomplete')
    version = getattr(spec, suite + '_version') or frozen['version']
    if benchmark == 'mimic-cdm' and frozen.get('identity_status') == 'reconstructed-from-current-source':
        require(frozen.get('version') == CDM_RECONSTRUCTED_VERSION
                and isinstance(frozen.get('reconstruction'), dict), 'reconstructed_provenance_required')
        version = CDM_RECONSTRUCTED_VERSION
    return ds, selected, version, source_sha, verified_artifacts


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_rows(path, values):
    path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in values), encoding='utf-8')


def prepare_bundle(*, source: Path, out: Path | None = None, nas_root: Path | None = None, benchmark: str, suite: str,
                   source_lock: Path, manifest: Path | None = None,
                   trusted_source_sha256: str | None = None):
    from ..catalog import suite_directory
    require(benchmark in REGISTRY and suite in {'sample', 'full'}, 'config_invalid')
    if nas_root is not None:
        nas_root = Path(nas_root).absolute()
        standard = suite_directory(nas_root, benchmark, suite)
        require(out is None or Path(out).absolute() == standard, 'resource_layout_invalid')
        out = standard
    require(out is not None, 'output_not_configured')
    source, out = Path(source), Path(out)
    no_symlinks(out.parent)
    require(not out.exists() and not out.is_symlink(), 'output_exists')
    require(source.resolve() != out.resolve() and source.resolve() not in out.resolve().parents
            and out.resolve() not in source.resolve().parents, 'output_overlaps_source')
    ds, selected, version, source_sha, verified_artifacts = frozen_selection(
        source, benchmark, suite, source_lock, manifest, trusted_source_sha256)
    ids = [ep.id for ep in selected]
    artifacts = {ev.file for ep in selected for t in ep.turns for ev in t.evidence if ev.file}
    artifact_root = source / 'artifacts' if artifacts else None
    artifact_hashes = {}
    for relative in sorted(artifacts):
        path = artifact_file(artifact_root, relative)
        artifact_hashes[relative] = verified_artifacts[relative] if verified_artifacts is not None else digest(path)
    tool_files = []
    if REGISTRY[benchmark].tools:
        tool_files = list(REGISTRY[benchmark].tool_files)
        if benchmark == 'mimic-cdm':
            declared = read_json(source / 'tool_data_files.json')
            require(isinstance(declared, list) and len(declared) == len(tool_files)
                    and set(declared) == set(tool_files), 'tool_data_invalid')
    # NAS remains authoritative. Only small metadata and locks are written here;
    # source images, references and tool data are never copied or linked.
    out.mkdir(parents=True, exist_ok=False)
    try:
        inputs, evaluation, tools = out / 'inputs', out / 'evaluation', out / 'tools'
        for p in (inputs, evaluation, *([tools] if tool_files else [])):
            p.mkdir()
        write_json(inputs / 'dataset.json', {'schema': 'ama-dataset', 'name': ds.info.name,
                                            'splits': {suite: ids}})
        write_rows(inputs / 'episodes.jsonl', [ep.model_dump(mode='json', exclude_none=True) for ep in selected])
        (inputs / 'instructions.txt').write_text((source / 'instructions.txt').read_text(encoding='utf-8'), encoding='utf-8')
        lock = {'schema': 'ama-regression-input-v1', 'benchmark': benchmark, 'suite': suite,
                'version': version, 'scorer': REGISTRY[benchmark].scorer,
                'source_lock_sha256': source_sha, 'episode_ids': ids,
                'expected_turns': {ep.id: [t.id for t in ep.turns] for ep in selected},
                'files': {rel: digest(inputs / rel) for rel in sorted(BASE_FILES)},
                'artifact_files': artifact_hashes}
        write_json(inputs / 'input-lock.json', lock)
        input_sha = digest(inputs / 'input-lock.json')
        counts = verify_inputs(inputs, lock_sha256=input_sha, benchmark=benchmark, suite=suite,
                               version=version, scorer=REGISTRY[benchmark].scorer, artifact_root=artifact_root)
        write_json(evaluation / 'scoring-lock.json', {
            'schema': 'ama-regression-scoring-v1', 'benchmark': benchmark, 'suite': suite,
            'version': version, 'scorer': REGISTRY[benchmark].scorer, 'input_lock_sha256': input_sha,
            'source_lock_sha256': source_sha,
            'files': {rel: digest(source / rel) for rel in ['targets.jsonl', 'eval.json']},
            'selected_targets_sha256': canonical([ds.targets[eid].model_dump(mode='json') for eid in ids])})
        tool_hashes = {}
        for relative in tool_files:
            path = source / relative
            require(not path.is_symlink() and path.resolve().parent == source.resolve(), 'tool_data_invalid')
            tool_hashes[relative] = digest(path)
        if benchmark == 'medagentbench':
            scoring_lock = read_json(evaluation / 'scoring-lock.json')
            scoring_lock['tool_files'] = tool_hashes
            write_json(evaluation / 'scoring-lock.json', scoring_lock)
        tool_data = {'source_version': version, 'transform_version': 'ama-regression-projection-v1',
                     'data_sha256': canonical(tool_hashes) if tool_hashes else None,
                     'database_sha256': None, 'index_sha256': None,
                     'resource_root': str(source.resolve()) if tool_hashes else None,
                     'status': 'prepared' if tool_hashes else 'unprepared'}
        if tool_files:
            write_json(tools / 'tool-data.json', {**tool_data, 'files': tool_hashes,
                       'input_lock_sha256': input_sha, 'source_lock_sha256': source_sha})
        binding = {'version': version, 'scorer': REGISTRY[benchmark].scorer,
                   'inputs': {'directory': str(inputs.resolve()), 'lock_sha256': input_sha,
                              'artifact_root': str(artifact_root.resolve()) if artifact_root else None},
                   'evaluation': {'directory': str(evaluation.resolve()),
                                  'lock_sha256': digest(evaluation / 'scoring-lock.json'),
                                  'targets_file': str((source / 'targets.jsonl').resolve()),
                                  'rules_file': str((source / 'eval.json').resolve())},
                   'model': None, 'budget': None, 'tool_data': tool_data if tool_files else None}
        if nas_root is not None:
            # Every resource reference must stay inside the configured NAS root.
            for block, fields in ((binding['inputs'], ('directory', 'artifact_root')),
                                  (binding['evaluation'], ('directory', 'targets_file', 'rules_file')),
                                  (tool_data, ('resource_root',))):
                for field in fields:
                    if block.get(field):
                        try:
                            block[field] = str(Path(block[field]).relative_to(nas_root))
                        except ValueError:
                            raise RegressionError('resource_outside_nas_root') from None
            if tool_files:
                write_json(tools / 'tool-data.json', {**tool_data, 'files': tool_hashes,
                    'input_lock_sha256': input_sha, 'source_lock_sha256': source_sha})
        write_json(out / 'scope.json', binding)
        # Validate evaluator bindings only in this explicit offline preparation.
        from .inputs import InputLock
        from .config import Scope
        from .execution import score_lock, project_targets
        validated = Scope.model_validate(binding)
        scoring = score_lock(validated, name=benchmark, suite=suite, base=nas_root or Path('/'))
        # Check target identity without leaving an additional copy behind.
        scratch = evaluation / '.selected-targets.jsonl'
        project_targets(validated, InputLock.model_validate(read_json(inputs / 'input-lock.json')), scoring, scratch,
                        base=nas_root or Path('/'))
        scratch.unlink()
        manifest = {'schema': 'ama-evaluation-suite-v1', 'benchmark': benchmark, 'suite': suite,
                    'version': version, 'source_lock_sha256': source_sha, 'scope': binding,
                    'episodes': counts['episodes'], 'turns': counts['turns'],
                    'sample_exception': REGISTRY[benchmark].sample_exception if suite == 'sample' else None,
                    'identity_status': read_json(source_lock).get('identity_status', 'source-locked'),
                    'resource_base': 'nas_root' if nas_root else 'absolute'}
        write_json(out / 'manifest.json', manifest)
        # Last write is the completion marker, after input and evaluator validation.
        write_json(out / 'prepared.json', {'schema': 'ama-regression-prepared-v1',
                   'benchmark': benchmark, 'suite': suite, 'input_lock_sha256': input_sha,
                   'scoring_lock_sha256': binding['evaluation']['lock_sha256'],
                   'manifest_sha256': digest(out / 'manifest.json'),
                   'storage_mode': 'nas_readonly_reference'})
        for p in out.rglob('*'):
            if p.is_file():
                p.chmod(0o444)
    except BaseException:
        shutil.rmtree(out)
        raise
    return {'schema': 'ama-regression-prepare-report-v1', 'stage': 'offline_preparation',
            'acceptance': 'not_run', 'benchmark': benchmark, 'suite': suite,
            'storage_mode': 'nas_readonly_reference', 'status': 'prepared', **counts}
