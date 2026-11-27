"""Offline MedXpertQA MM adapter. No source code is executed."""
from __future__ import annotations

import json
import tempfile
import zipfile
from pathlib import Path

from ..data import validate_dataset
from ..regression.inputs import digest

REPOSITORY = 'TsinghuaC3I/MedXpertQA'
REVISION = '7e7c465a68eb2b866926bfa59c8c9d17a8daba65'
SCORER = 'medxpertqa_mm_v1'
INSTRUCTIONS = 'Answer the medical question using all supplied images. Return answer as {"choice":"A"}, using exactly one supplied option label. Use exactly the envelope fields answer, citations, reasoning_summary; cite supplied evidence IDs and give a concise explanation. Do not emit turn_id.\n'


def configure_cli(parser):
    parser.add_argument('--source-lock', type=Path, required=True)


def import_from_cli(args):
    return import_medxpertqa_mm(args.source, args.out, source_lock=args.source_lock)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def import_medxpertqa_mm(source, out, *, source_lock):
    """Verify snapshot bytes, preserve split/option/image order, publish atomically."""
    from PIL import Image
    from io import BytesIO
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    lock = json.loads(Path(source_lock).read_text())
    if lock.get('repository') != REPOSITORY or lock.get('revision') != REVISION:
        raise ValueError('wrong source identity')
    expected = {'MM/dev.jsonl', 'MM/test.jsonl', 'images.zip'}
    if {f['path'] for f in lock['files']} != expected or len(lock['files']) != 3:
        raise ValueError('incomplete snapshot lock')
    for f in lock['files']:
        p = source / f['path']
        if not p.is_file() or p.is_symlink() or source.resolve() not in p.resolve().parents or digest(p) != f['sha256']:
            raise ValueError('snapshot digest drift: ' + f['path'])
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'dataset'; stage.mkdir()
        (stage / 'artifacts').mkdir()
        episodes, targets, provenance, splits, seen, images = [], [], [], {}, set(), {}
        with zipfile.ZipFile(source / 'images.zip') as archive:
            member_list = archive.namelist()
            members = set(member_list)
            if len(member_list) != len(members):
                raise ValueError('duplicate archive members')
            for split in ('dev', 'test'):
                splits[split] = []
                for line in (source / 'MM' / f'{split}.jsonl').read_text().splitlines():
                    row = json.loads(line)
                    eid, options, refs = row['id'], row['options'], row['images']
                    if not isinstance(eid, str) or not eid.startswith('MM-') or eid in seen:
                        raise ValueError('invalid or duplicate MM id')
                    if (not isinstance(options, dict) or list(options) != [chr(65+i) for i in range(len(options))]
                            or not options or any(not isinstance(v, str) or not v for v in options.values())
                            or row['label'] not in options or not isinstance(row['question'], str) or not row['question']
                            or not isinstance(refs, list) or not refs):
                        raise ValueError('invalid question/options/label/images')
                    seen.add(eid); splits[split].append(eid)
                    evidence = [{'id': 'question', 'type': 'text', 'text': row['question'] + '\n\n' + '\n'.join(f'{k}: {v}' for k, v in options.items())}]
                    hashes = []
                    for i, ref in enumerate(refs):
                        if not isinstance(ref, str) or Path(ref).name != ref:
                            raise ValueError('unsafe image reference')
                        member = 'images/' + ref
                        if member not in members:
                            raise ValueError('missing image: ' + member)
                        if ref not in images:
                            content = archive.read(member)
                            with Image.open(BytesIO(content)) as image:
                                image.verify()
                            dest = stage / 'artifacts' / ref; dest.write_bytes(content)
                            images[ref] = digest(dest)
                        hashes.append(images[ref])
                        evidence.append({'id': f'image{i+1}', 'type': 'image', 'file': 'artifacts/' + ref})
                    episodes.append({'id': eid, 'turns': [{'id': 't1', 'evidence': evidence}]})
                    targets.append({'id': eid, 'turns': {'t1': {'answer': {'choice': row['label']}, 'options': list(options),
                        **{k: row.get(k) for k in ('medical_task', 'body_system', 'question_type')}}}})
                    provenance.append({'id': eid, 'split': split, 'images': refs, 'image_sha256': hashes})
        write(stage / 'dataset.json', {'schema': 'ama-dataset', 'name': 'medxpertqa-mm', 'splits': splits})
        for name, rows in [('episodes', episodes), ('targets', targets), ('provenance', provenance)]:
            (stage / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        write(stage / 'eval.json', {'scorer': SCORER})
        (stage / 'instructions.txt').write_text(INSTRUCTIONS)
        report = {**lock, 'split_counts': {k: len(v) for k, v in splits.items()}, 'images': images}
        write(stage / 'import_report.json', report)
        errors = validate_dataset(stage)
        if errors:
            raise ValueError(errors)
        if out.exists():
            raise FileExistsError(out)
        stage.rename(out)
    return report


def score(dataset, decisions, *, histories=None):
    """Exact label accuracy; never mine free text or remove failed items."""
    from ..scorer import expected_rows, _rate
    if set(decisions) - {e.id for e in dataset.episodes}:
        raise ValueError('unknown prediction episode')
    per, correct, valid, compliant = {}, 0, 0, 0
    for ep in dataset.episodes:
        if len(ep.turns) != 1 or len(decisions.get(ep.id, [])) > 1:
            raise ValueError('expected one turn and at most one prediction')
        if any(r['turn_id'] != ep.turns[0].id for r in decisions.get(ep.id, [])):
            raise ValueError('unknown prediction turn')
        target = dataset.targets[ep.id].turns[ep.turns[0].id]
        labels = target['options']; wanted = target['answer']['choice']
        if wanted not in labels:
            raise ValueError('invalid target')
        row = expected_rows(ep, decisions)[0]; d = row['decision']
        a = d.get('answer') if isinstance(d, dict) else None
        choice = a.get('choice') if isinstance(a, dict) and set(a) == {'choice'} else a if isinstance(a, str) else None
        ok = isinstance(choice, str) and choice in labels
        fmt = isinstance(a, dict) and ok and (row.get('output_validation') or {}).get('strict_compliance') is True
        hit = ok and choice == wanted
        correct += hit; valid += ok; compliant += fmt
        per[ep.id] = {'correct': hit, 'valid_answer': ok, 'ama_format': fmt, 'termination': row['termination']}
    n = len(dataset.episodes)
    return {'scorer': SCORER, 'per_episode': per, 'aggregate': {
        'accuracy': _rate(correct, n), 'valid_answer_rate': _rate(valid, n), 'ama_format_rate': _rate(compliant, n)}}


def cohort_identity(source):
    """Content identity covers evaluator files and every image, before projection."""
    source = Path(source)
    names = ['dataset.json', 'episodes.jsonl', 'targets.jsonl', 'instructions.txt', 'eval.json', 'import_report.json', 'provenance.jsonl']
    names += sorted(str(p.relative_to(source)) for p in (source / 'artifacts').rglob('*') if p.is_file())
    return {name: digest(source / name) for name in names}


def freeze_cohort(source, out, *, suite):
    """Use shared cohort schema; rank source IDs by SHA256(seed + ID)."""
    import hashlib
    from ..data import load_dataset
    if suite not in {'sample', 'full', 'test200', 'test150'}:
        raise ValueError('unknown cohort')
    if Path(out).exists():
        raise FileExistsError(out)
    ds = load_dataset(source)
    pool = ds.info.splits['test']
    ranked = sorted(pool, key=lambda eid: (hashlib.sha256(('42:' + eid).encode()).hexdigest(), eid))
    count = {'sample': 100, 'test200': 200, 'test150': 150, 'full': len(pool)}[suite]
    if len(pool) < count:
        raise ValueError('insufficient test population')
    write(Path(out), {'schema': 'ama-regression-cohort-v1', 'benchmark': 'medxpertqa-mm',
        'suite': suite, 'version': 'mm-test-sha256-seed42-v1', 'scorer': SCORER,
        'source_split': 'test', 'candidate_ids': pool, 'seed': 42,
        'selection': 'ascending SHA256(UTF8("42:" + id)), id tie-break; full retains source order',
        'episode_ids': pool if suite == 'full' else ranked[:count], 'source_identity': cohort_identity(source)})
