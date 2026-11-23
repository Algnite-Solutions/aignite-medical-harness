"""Offline HCC importer: frozen validation patients and one labeled research pool."""
from __future__ import annotations

import csv
import hashlib
import hmac
import json
from collections import Counter
from pathlib import Path

from ..data import validate_dataset
from ..hcc_score import SCORER, censor_survival
from .hcc_source import (INITIAL, LABS, SEQUENCES, clean, number, align_rows, audit_endpoint,
                         _clinical_rows, _features, _sha, _json, _jsonl, _read_jsonl, _remove_output_tree)

PROTOCOL = 'hcc-fixed85-research369-v2'
SPLIT_SCHEMA = 'ama-hcc-split-v2'
INSTRUCTIONS = '''Estimate the target patient's cumulative incidence of postoperative HCC recurrence by day 730.
Return answer {"risk_730d": a finite probability between 0 and 1}, or null when evidence is insufficient.
Death before recurrence is a competing event; early censoring is not a known negative.
Use the released preoperative clinical/laboratory evidence. When research_run is available, ask the
independent research agent to analyze the supplied target.json and cohort.jsonl and explain its
method, missingness and uncertainty. Numerical MRI features are supplied as files to research;
the sequence inventory in the parent observation does not itself provide feature values.
The fixed labeled research cohort excludes ALL validation patients. Fit preprocessing, feature
selection, models and internal cross-validation using research patients only; apply the fitted
transforms to the current target. Never infer outcomes from IDs. Distinguish individualized risk
from a cohort-average estimate. No postoperative predictors, raw MRI or paper/code references
are supplied. Cite only released evidence. Do not fabricate a result when research fails.
Clinical timing is user-attested; examination dates and some measurement units are unavailable.
Endpoint interpretation and time units remain under audit. This is development validation,
not an untouched external test or a clinically validated prediction.
'''


def configure_cli(parser):
    parser.add_argument('--radiomics-root', '--legacy-root', dest='radiomics_root', type=Path, required=True)
    parser.add_argument('--identity-key', type=Path, required=True)
    parser.add_argument('--split-lock', type=Path, required=True)
    parser.add_argument('--image-root', type=Path)


def import_from_cli(args):
    return build(args.source, args.radiomics_root, args.out, identity_key=args.identity_key,
                 split_lock=args.split_lock, image_root=args.image_root)


def load_split(path):
    lock = json.loads(Path(path).read_text())
    if lock.get('schema') != SPLIT_SCHEMA or lock.get('protocol') != PROTOCOL:
        raise ValueError('unsupported HCC split lock')
    for key in ('eligible_ids', 'validation_ids', 'research_ids', 'previous17_ids'):
        values = lock.get(key)
        if (not isinstance(values, list) or not values
                or any(not isinstance(x, str) or not x.startswith('hcc-') or
                       len(x) != 28 or any(c not in '0123456789abcdef' for c in x[4:]) for x in values)
                or values != sorted(set(values))):
            raise ValueError('invalid or duplicate split identities: ' + key)
    eligible, validation, research = (set(lock[k]) for k in ('eligible_ids', 'validation_ids', 'research_ids'))
    if (validation & research or validation | research != eligible
            or not set(lock['previous17_ids']) <= validation
            or lock.get('smoke_id') not in lock['previous17_ids']):
        raise ValueError('overlapping or inconsistent HCC split')
    if lock.get('data_class') not in ('private', 'synthetic'):
        raise ValueError('explicit source data class required')
    return lock


def freeze_split(legacy_dataset, previous_ids, out, *, smoke_id=None):
    """One-time migration from the reviewed historical source; never resample."""
    root, out = Path(legacy_dataset), Path(out)
    if out.exists():
        raise ValueError('split output exists')
    info = json.loads((root / 'dataset.json').read_text())
    rows = _read_jsonl(root / 'all_endpoints.jsonl')
    targets = {row['id']: row['turns']['t1'] for row in rows}
    eligible = sorted(targets)
    validation = sorted(eid for eid in info['splits']['sample'] if targets[eid]['sequence_count'] == 6)
    previous = sorted(previous_ids)
    if (len(rows) != len(targets) or len(eligible) != 454
            or sorted(info['splits']['full']) != eligible
            or len(info['splits']['sample']) != 100 or len(set(info['splits']['sample'])) != 100
            or len(validation) != 85
            or len(previous) != 17 or len(set(previous)) != 17 or not set(previous) <= set(validation)):
        raise ValueError('historical 454/85/17 identities do not match')
    lock = {'schema': SPLIT_SCHEMA, 'protocol': PROTOCOL, 'data_class': 'private',
        'eligible_ids': eligible, 'validation_ids': validation,
        'research_ids': sorted(set(eligible) - set(validation)), 'previous17_ids': previous,
        'smoke_id': smoke_id or previous[0],
        'source_sha256': json.loads((root / 'import_report.json').read_text())['source_sha256'],
        'historical_dataset_sha256': _sha(root / 'dataset.json'),
        'selection': 'Original seed-42 100-patient selection, restricted to six numerical MRI sequences; IDs frozen, no resampling.'}
    out.parent.mkdir(parents=True, exist_ok=True)
    _json(out, lock)
    try:
        load_split(out)
    except Exception:
        out.unlink()
        raise
    return lock


def build(clinical_path, radiomics_root, out, *, identity_key, split_lock, image_root=None):
    clinical_path, radiomics_root, out = Path(clinical_path), Path(radiomics_root), Path(out)
    if out.exists():
        raise ValueError('output exists')
    lock = load_split(split_lock)
    secret = Path(identity_key).read_bytes()
    if len(secret) < 32:
        raise ValueError('identity key requires at least 32 private bytes')
    series, feature_hashes = _features(radiomics_root)
    source_hashes = {'clinical': _sha(clinical_path), 'baseline': _sha(radiomics_root / 'baseline.csv'),
                     'features': feature_hashes}
    if source_hashes != lock['source_sha256']:
        raise ValueError('source hash drift; review and version the source and split together')
    with (radiomics_root / 'baseline.csv').open(newline='', encoding='utf-8-sig') as stream:
        baseline = list(csv.DictReader(stream))
    matched = align_rows(_clinical_rows(clinical_path), baseline)
    cases, endpoints, private, quarantined, flags, image_missing = {}, {}, [], [], [], []
    missing, image_counts = Counter(), Counter()
    for raw, legacy_id in matched:
        eid = 'hcc-' + hmac.new(secret, str(raw['ID']).encode(), hashlib.sha256).hexdigest()[:24]
        index = {'episode_id': eid, 'source_id': str(raw['ID']), 'legacy_patient_id': legacy_id,
                 'alignment': 'reconstructed-exact-clinical-match'}
        private.append(index)
        features = series.get(legacy_id, {})
        if image_root:
            images = {}
            for seq in SEQUENCES:
                paths = {kind: Path(image_root) / seq / kind / (str(raw['ID']) + '.nii.gz')
                         for kind in ('images', 'masks')}
                images[seq] = {kind: str(path) if path.is_file() else None for kind, path in paths.items()}
                for kind, path in images[seq].items():
                    image_counts[seq + '_' + kind] += int(path is not None)
                if seq in features and not all(images[seq].values()):
                    image_missing.append({'episode_id': eid, 'sequence': seq,
                                          'image_present': bool(images[seq]['images']),
                                          'mask_present': bool(images[seq]['masks'])})
            index['image_files'] = images
        endpoint = audit_endpoint(raw)
        if not endpoint['valid']:
            quarantined.append({'episode_id': eid, 'reason': endpoint['reason']})
            continue
        if eid in cases:
            raise ValueError('duplicate source patient identity')
        clinical = {name: clean(raw.get(name)) for name in INITIAL + LABS}
        for name, value in clinical.items():
            missing[name] += int(value is None)
        height, alb = number(raw.get('height')), number(raw.get('ALB'))
        if height is not None:
            flags.append({'episode_id': eid, 'field': 'height', 'flag':
                          'meter_scale' if height < 3 else 'centimeter_scale' if height >= 100 else 'ambiguous_scale'})
        if alb is not None and not 10 <= alb <= 60:
            flags.append({'episode_id': eid, 'field': 'ALB', 'flag': 'outside_10_to_60_review_only'})
        cases[eid] = {'id': eid, 'clinical': clinical, 'features': features,
                      'available_sequences': [seq for seq in SEQUENCES if seq in features]}
        endpoints[eid] = endpoint
    if sorted(cases) != lock['eligible_ids']:
        raise ValueError('eligible patient identity drift (source, endpoint audit or identity key changed)')
    if any(len(cases[eid]['features']) != 6 for eid in lock['validation_ids']):
        raise ValueError('validation sequence coverage drift')
    research = [{**cases[eid], 'endpoint': endpoints[eid]} for eid in lock['research_ids']]
    episodes = []
    for eid in lock['validation_ids']:
        case = cases[eid]
        episodes.append({'id': eid, 'turns': [{'id': 't1', 'evidence': [
            {'id': 'preoperative_history', 'text': json.dumps({k: case['clinical'][k] for k in INITIAL}, ensure_ascii=False)},
            {'id': 'preoperative_labs', 'text': json.dumps({k: case['clinical'][k] for k in LABS}, ensure_ascii=False)},
            {'id': 'mri_numerical_features', 'text': 'Six-sequence numerical MRI is in the authorized target.json research input. Inventory: ' + ', '.join(case['available_sequences'])},
            {'id': 'research_cohort', 'text': f"A fixed cohort of {len(research)} other patients is available in cohort.jsonl. All validation patients are excluded. Missing sequences are explicit."},
        ]}]})
    out.mkdir(parents=True)
    try:
        (out / 'research/targets').mkdir(parents=True)
        (out / 'private').mkdir(mode=0o700)
        _json(out / 'dataset.json', {'schema': 'ama-dataset', 'name': 'hcc-prognosis', 'splits': {
            'validation': lock['validation_ids'], 'historical17': lock['previous17_ids'], 'smoke': [lock['smoke_id']]}})
        _jsonl(out / 'episodes.jsonl', episodes)
        (out / 'instructions.txt').write_text(INSTRUCTIONS)
        _jsonl(out / 'research/cohort.jsonl', research)
        for eid in lock['validation_ids']:
            _json(out / 'research/targets' / (eid + '.json'), cases[eid])
        _jsonl(out / 'targets.jsonl', [{'id': eid, 'turns': {'t1': {
            'endpoint': endpoints[eid], 'sequence_count': len(cases[eid]['features'])}}} for eid in lock['validation_ids']])
        _json(out / 'eval.json', {'scorer': SCORER, 'rules': {'protocol': PROTOCOL, 'horizon_days': 730,
            'endpoint_status': 'audit_pending', 'validation_ids': lock['validation_ids'],
            'research_count': len(research), 'research_sha256': _sha(out / 'research/cohort.jsonl'),
            'split_sha256': _sha(split_lock),
            'censoring_steps': censor_survival([r['endpoint'] for r in research])}})
        _json(out / 'split-lock.json', lock)
        files = ['dataset.json', 'episodes.jsonl', 'instructions.txt', 'research/cohort.jsonl'] + [
            'research/targets/' + eid + '.json' for eid in lock['validation_ids']]
        _json(out / 'data-lock.json', {'schema': 'ama-hcc-inputs-v2', 'protocol': PROTOCOL,
            'data_class': lock['data_class'], 'research_count': len(research),
            'research_ids': lock['research_ids'], 'validation_ids': lock['validation_ids'],
            'files': {name: _sha(out / name) for name in files}})
        for suite, ids in [('sample', lock['previous17_ids']), ('full', lock['validation_ids'])]:
            _json(out / (suite + '-cohort.lock.json'), {'schema': 'ama-regression-cohort-v1',
                'benchmark': 'hcc-prognosis', 'suite': suite, 'scorer': SCORER,
                'version': PROTOCOL + '-' + suite, 'episode_ids': ids})
        _jsonl(out / 'private/identity-index.jsonl', private)
        _jsonl(out / 'private/quarantine.jsonl', quarantined)
        _jsonl(out / 'private/field-flags.jsonl', flags)
        _jsonl(out / 'private/feature-image-missing.jsonl', image_missing)
        report = {'schema': 'ama-hcc-import-audit-v2', 'protocol': PROTOCOL, 'clinical_rows': len(matched),
            'eligible': len(cases), 'quarantined': len(quarantined), 'validation_count': len(episodes),
            'research_count': len(research), 'previous17_count': len(lock['previous17_ids']),
            'source_sha256': source_hashes, 'split_sha256': _sha(split_lock),
            'sequence_coverage': dict(sorted(Counter(len(c['features']) for c in cases.values()).items())),
            'research_sequence_coverage': dict(sorted(Counter(len(c['features']) for c in research).items())),
            'preoperative_missing_counts': dict(missing), 'feature_image_missing_count': len(image_missing),
            'image_file_counts': dict(image_counts), 'alignment': 'reconstructed-exact-clinical-match',
            'endpoint_status': 'audit_pending', 'time_unit': 'days_inferred_from_prior_task',
            'preoperative_timing': 'user-attested; exact examination dates unavailable'}
        _json(out / 'import_report.json', report)
        errors = validate_dataset(out)
        if errors:
            raise ValueError('invalid HCC dataset: ' + '; '.join(errors))
    except Exception:
        _remove_output_tree(out)
        raise
    return {'outputs': [str(out)], **report}
