"""HCC data preparation and standalone output validation, never an agent runner.

python -m ama.hcc_dataset --help
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

from .data import Decision, Evidence, load_dataset
from .hcc_protocol import analysis_instructions, AMA_PARENT, GROUNDING_ANALYSIS, GROUNDING_PARENT
from .hcc_score import valid_risk
from .importers.hcc_prognosis import PROTOCOL, freeze_split
from .importers.hcc_source import INITIAL, LABS, SEQUENCES, _sha, _json, _jsonl, _remove_output_tree
from .research.config import ResearchConfig


def stage_radiomics(source, out):
    """Copy only the seven approved table names into a new versioned snapshot."""
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError('radiomics snapshot output exists')
    names = ['baseline.csv'] + ['features/tumor_' + seq.replace('-', '_') + '_rad_features.csv' for seq in SEQUENCES]
    hashes = {name: _sha(source / name) for name in names}
    out.mkdir(parents=True)
    try:
        (out / 'features').mkdir()
        for name in names:
            shutil.copyfile(source / name, out / name)
            if _sha(out / name) != hashes[name]:
                raise ValueError('source changed during radiomics staging')
        _json(out / 'source-lock.json', {'schema': 'ama-hcc-radiomics-snapshot-v1', 'files': hashes})
    except Exception:
        _remove_output_tree(out)
        raise
    return {'radiomics_root': str(out), 'files': len(names)}


def checked_file(root, relative, hashes):
    path = root / relative
    if (relative not in hashes or path.is_symlink() or not path.is_file()
            or root.resolve() not in path.resolve().parents or _sha(path) != hashes[relative]):
        raise ValueError('HCC input hash/path drift: ' + relative)
    return path


def validate_record(row, *, labeled):
    expected = {'id', 'clinical', 'features', 'available_sequences'} | ({'endpoint'} if labeled else set())
    if set(row) != expected or set(row['clinical']) != set(INITIAL + LABS):
        raise ValueError('unexpected predictor fields')
    if (not set(row['features']) <= set(SEQUENCES)
            or row['available_sequences'] != [s for s in SEQUENCES if s in row['features']]):
        raise ValueError('invalid sequence inventory')
    for features in row['features'].values():
        if not isinstance(features, dict) or any(v is not None and (type(v) not in (int, float) or not math.isfinite(v)) for v in features.values()):
            raise ValueError('numerical features required')


def prepare_case(source, episode_id, out, *, image='ama-scientific-research:swerex-1.4.0', isolation_receipt=None,
                 condition='research', references=None, reference_hashes=None, grounding=False, source_root=None):
    """One shared cohort copy per export root; one small configuration per case."""
    if condition not in {'research', 'target_only', 'paper_code'}:
        raise ValueError('unknown HCC condition')
    reference_files = {}
    if condition == 'paper_code':
        if not references or not reference_hashes:
            raise ValueError('paper_code requires a locked reference bundle')
        for name, sha in reference_hashes.items():
            if Path(name).name != name or not name or name.startswith('.'):
                raise ValueError('invalid reference filename')
            reference_files[name] = checked_file(Path(references).resolve(), name, reference_hashes)
    elif references or reference_hashes:
        raise ValueError('reference bundle is only permitted in paper_code')
    source, out = Path(source).resolve(), Path(out).absolute()
    lock = json.loads((source / 'data-lock.json').read_text())
    if lock.get('schema') != 'ama-hcc-inputs-v2' or lock.get('protocol') != PROTOCOL:
        raise ValueError('unsupported HCC input lock')
    if episode_id not in lock['validation_ids']:
        raise ValueError('episode outside frozen validation cohort')
    # Validate ID before it is used in a path, including tampered lock files.
    if len(episode_id) != 28 or not episode_id.startswith('hcc-') or any(c not in '0123456789abcdef' for c in episode_id[4:]):
        raise ValueError('invalid patient ID')
    if lock['data_class'] == 'private' and isolation_receipt is None:
        raise ValueError('private preparation requires an isolation receipt path; runtime verifies it before inference')
    hashes = lock['files']
    for name in ('dataset.json', 'episodes.jsonl', 'instructions.txt'):
        checked_file(source, name, hashes)
    target = checked_file(source, 'research/targets/' + episode_id + '.json', hashes)
    cohort = checked_file(source, 'research/cohort.jsonl', hashes)
    target_record = json.loads(target.read_text())
    validate_record(target_record, labeled=False)
    if target_record['id'] != episode_id:
        raise ValueError('target patient mismatch')
    seen = set()
    with cohort.open() as stream:
        for line in stream:
            row = json.loads(line)
            validate_record(row, labeled=True)
            if row['id'] in seen or row['id'] in lock['validation_ids']:
                raise ValueError('duplicate or validation patient in research cohort')
            seen.add(row['id'])
    if seen != set(lock['research_ids']) or len(seen) != lock['research_count']:
        raise ValueError('research cohort membership drift')
    dataset = load_dataset(source, with_targets=False)
    episode = dataset.episode(episode_id)
    if episode is None or len(episode.turns) != 1 or episode.turns[0].id != 't1':
        raise ValueError('invalid HCC target episode')
    # Do not traverse or copy any evaluator, private audit, or raw source file.
    if source == out or source in out.parents or out in source.parents:
        raise ValueError('export must be separate from the source dataset')
    if any(p.is_symlink() for p in (out, *out.parents)):
        raise ValueError('export path contains a symlink')
    case = out / 'cases' / episode_id
    if case.exists():
        raise ValueError('case output exists')
    if (out / 'cases').is_symlink():
        raise ValueError('export directories must not be symlinks')
    shared_file = None
    if condition != 'target_only':
        shared = out / 'shared'
        if shared.is_symlink() or (out / 'cases').is_symlink():
            raise ValueError('export directories must not be symlinks')
        shared.mkdir(parents=True, exist_ok=True)
        shared_file = shared / (hashes['research/cohort.jsonl'] + '.jsonl')
        if shared_file.is_symlink():
            raise ValueError('shared cohort must not be a symlink')
        if shared_file.exists():
            if shared_file.is_symlink() or _sha(shared_file) != hashes['research/cohort.jsonl']:
                raise ValueError('shared cohort content drift')
        else:
            with tempfile.NamedTemporaryFile(dir=shared, delete=False) as f:
                temporary = Path(f.name)
            try:
                shutil.copyfile(cohort, temporary)
                if _sha(temporary) != hashes['research/cohort.jsonl']:
                    raise ValueError('cohort changed during export')
                temporary.chmod(0o444)
                temporary.replace(shared_file)
            finally:
                temporary.unlink(missing_ok=True)
    inputs = case / 'inputs'
    inputs.mkdir(parents=True)
    try:
        _json(inputs / 'dataset.json', {'schema': 'ama-dataset', 'name': 'hcc-prognosis',
                                       'splits': {'case': [episode_id]}})
        episode = episode.model_copy(deep=True)
        if condition == 'target_only':
            episode.turns[0].evidence = [e for e in episode.turns[0].evidence if e.id != 'research_cohort']
        if condition == 'paper_code':
            episode.turns[0].evidence.append(Evidence(id='paper_code_references',
                text='The hash-verified historical paper, supplement, feature panel and author code are provided as reference-* files.'))
        _jsonl(inputs / 'episodes.jsonl', [episode.model_dump(mode='json', exclude_none=True)])
        if condition == 'research' and not grounding:
            shutil.copyfile(source / 'instructions.txt', inputs / 'instructions.txt')
        else:
            instructions = ((source / 'instructions.txt').read_text(encoding='utf-8')
                            if condition == 'research' else analysis_instructions(condition))
            parent = AMA_PARENT
            if grounding:
                instructions += GROUNDING_ANALYSIS
                parent = GROUNDING_PARENT
                if condition != 'research':
                    parent += ('\nTell the research agent to read /input/cohort/analysis-instructions.txt in full. '
                               'Require the executed prediction.json, analysis_manifest.json, literature.json, '
                               'analysis source, and cluster_information.json for paper_code in the sealed artifacts.')
            (inputs / 'instructions.txt').write_text(instructions + '\n' + parent, encoding='utf-8')
            if condition != 'research':
                (inputs / 'analysis-instructions.txt').write_text(instructions, encoding='utf-8')
        shutil.copyfile(target, inputs / 'target.json')
        if _sha(inputs / 'target.json') != hashes['research/targets/' + episode_id + '.json']:
            raise ValueError('target changed during export')
        cfg_inputs = [{'name': 'target.json', 'path': 'inputs/target.json', 'sha256': _sha(inputs / 'target.json')}]
        file_list = [{'path': 'target.json', 'sha256': _sha(inputs / 'target.json'), 'evidence_id': 'mri_numerical_features'}]
        if shared_file is not None:
            cfg_inputs.append({'name': 'cohort.jsonl', 'path': str(shared_file.resolve()), 'sha256': _sha(shared_file)})
            file_list.append({'path': '../../../shared/' + shared_file.name, 'sha256': _sha(shared_file), 'evidence_id': 'research_cohort'})
        if grounding and source_root is not None:
            from .hcc_origins import build_origin_maps

            maps = build_origin_maps(source, source_root, inputs / 'target.json', shared_file)
            map_dir = case / 'source-maps'
            map_dir.mkdir(mode=0o700)
            for item in cfg_inputs:
                mapping = maps['target.json' if item['name'] == 'target.json' else shared_file.name]
                path = map_dir / (item['name'] + '.json')
                _json(path, mapping)
                item['origins'] = {'path': str(path.relative_to(case)), 'sha256': _sha(path)}
        if condition != 'research':
            cfg_inputs.append({'name': 'analysis-instructions.txt', 'path': 'inputs/analysis-instructions.txt',
                               'sha256': _sha(inputs / 'analysis-instructions.txt')})
        for name, path in reference_files.items():
            dest = inputs / ('reference-' + name)
            shutil.copyfile(path, dest)
            if _sha(dest) != reference_hashes[name]:
                raise ValueError('reference changed during export')
            cfg_inputs.append({'name': dest.name, 'path': 'inputs/' + dest.name, 'sha256': _sha(dest)})
            file_list.append({'path': dest.name, 'sha256': _sha(dest), 'evidence_id': 'paper_code_references'})
        _json(inputs / 'input-files.json', {'episode_id': episode_id, 'turn_id': 't1', 'files': file_list})
        cfg = {'version': 1, 'inherit_parent_model': True, 'image': image,
               'data_class': lock['data_class'], 'inputs': cfg_inputs}
        if isolation_receipt is not None:
            cfg['isolation_receipt'] = str(Path(isolation_receipt).resolve())
        ResearchConfig.model_validate(cfg)
        _json(case / 'research.json', cfg)
        _json(case / 'case.json', {'protocol': PROTOCOL, 'episode_id': episode_id, 'turn_id': 't1',
            'source_data_lock_sha256': _sha(source / 'data-lock.json'),
            'data_class': lock['data_class'], 'condition': condition,
            'research_count': 0 if condition == 'target_only' else lock['research_count'],
            'research_ids': [] if condition == 'target_only' else lock['research_ids'],
            'validation_ids': lock['validation_ids'], 'reference_hashes': reference_hashes or {}})
    except Exception:
        _remove_output_tree(case)
        raise
    return {'case_directory': str(case), 'inputs_directory': str(inputs),
            'research_config': str(case / 'research.json'), 'shared_cohort': str(shared_file) if shared_file else None}


def validate_decision(case_directory, decision_file):
    case = Path(case_directory)
    ds = load_dataset(case / 'inputs', with_targets=False)
    episode = ds.episodes[0]
    raw = json.loads(Path(decision_file).read_text())
    if set(raw) != {'turn_id', 'answer', 'citations', 'reasoning_summary'}:
        raise ValueError('standalone output must be one stored AMA Decision')
    decision = Decision.model_validate(raw)
    if decision.turn_id != episode.turns[0].id:
        raise ValueError('wrong dataset turn_id')
    if decision.answer is not None and (not isinstance(decision.answer, dict)
            or set(decision.answer) != {'risk_730d'} or not valid_risk(decision.answer['risk_730d'])):
        raise ValueError('invalid risk_730d')
    released = {e.id for e in episode.turns[0].evidence}
    if len(set(decision.citations)) != len(decision.citations) or not set(decision.citations) <= released:
        raise ValueError('unreleased or duplicate evidence citation')
    return decision.model_dump()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    stage = commands.add_parser('stage-radiomics', help='copy baseline and six tables into a new NAS snapshot')
    stage.add_argument('--source', type=Path, required=True)
    stage.add_argument('--out', type=Path, required=True)
    freeze = commands.add_parser('freeze-split', help='one-time migration of reviewed 454/85/17 membership')
    freeze.add_argument('--legacy-dataset', type=Path, required=True)
    previous = freeze.add_mutually_exclusive_group(required=True)
    previous.add_argument('--previous-dataset', type=Path, help='archived 17-patient AMA dataset directory')
    previous.add_argument('--previous-config', type=Path, help='archived frozen-config.json containing episode_ids')
    freeze.add_argument('--smoke-id')
    freeze.add_argument('--out', type=Path, required=True)
    prepare = commands.add_parser('prepare-case', help='export visible data and native AMA research configuration')
    prepare.add_argument('--source', type=Path, required=True)
    prepare.add_argument('--episode', required=True)
    prepare.add_argument('--out', type=Path, required=True, help='shared export root for all prepared cases')
    prepare.add_argument('--image', default='ama-scientific-research:swerex-1.4.0')
    prepare.add_argument('--isolation-receipt', type=Path)
    prepare.add_argument('--condition', choices=['research', 'target_only', 'paper_code'], default='research')
    prepare.add_argument('--references', type=Path)
    prepare.add_argument('--reference-lock', type=Path, help='JSON object with reference_hashes')
    prepare.add_argument('--grounding', action='store_true', help='use the AMA claim-level evidence protocol')
    prepare.add_argument('--source-root', type=Path, help='authorized NAS data root for Grounding source maps')
    validate = commands.add_parser('validate-decision', help='validate a standalone Codex Decision, without scoring')
    validate.add_argument('--case-dir', type=Path, required=True)
    validate.add_argument('--decision', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'stage-radiomics':
        result = stage_radiomics(args.source, args.out)
    elif args.command == 'freeze-split':
        if args.previous_config:
            ids = json.loads(args.previous_config.read_text())['episode_ids']
            selection_sha = _sha(args.previous_config)
        else:
            ids = [ep.id for ep in load_dataset(args.previous_dataset, with_targets=False).episodes]
            selection_sha = _sha(args.previous_dataset / 'episodes.jsonl')
        result = freeze_split(args.legacy_dataset, ids, args.out, smoke_id=args.smoke_id)
        result['historical17_selection_sha256'] = selection_sha
        _json(args.out, result)
        result = {'split_lock': str(args.out), 'validation_count': len(result['validation_ids']),
                  'research_count': len(result['research_ids']), 'previous17_count': len(result['previous17_ids'])}
    elif args.command == 'prepare-case':
        result = prepare_case(args.source, args.episode, args.out, image=args.image, isolation_receipt=args.isolation_receipt,
            condition=args.condition, references=args.references, grounding=args.grounding, source_root=args.source_root,
            reference_hashes=json.loads(args.reference_lock.read_text())['reference_hashes'] if args.reference_lock else None)
    else:
        result = validate_decision(args.case_dir, args.decision)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
