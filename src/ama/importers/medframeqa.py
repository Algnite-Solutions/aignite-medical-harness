"""Offline, fail-closed MedFrameQA Parquet snapshot conversion."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
import string
from pathlib import Path
import shutil
import tempfile

from ..data import validate_dataset
from .pathvqa import _sha_file, _write_json

REPOSITORY = 'SuhaoYu1020/MedFrameQA'
INSTRUCTIONS = ('Answer the multiple-choice question using all supplied frames in their numbered order.\n'
                'The answer must be exactly one uppercase label from the supplied options. Cite the frame evidence used.\n')


def import_medframeqa(source: Path, out: Path):
    import pyarrow.parquet as pq
    from PIL import Image

    source, out = Path(source), Path(out)
    if out.exists():
        raise FileExistsError(f'refusing to overwrite {out}')
    manifest = json.loads((source / 'snapshot_manifest.json').read_text())
    revision = manifest.get('resolved_revision', '')
    if manifest.get('repository') != REPOSITORY or len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
        raise ValueError('snapshot requires repository and resolved 40-character revision')
    files = manifest.get('files', [])
    if not files or len({x['path'] for x in files}) != len(files):
        raise ValueError('missing or duplicate snapshot files')
    for item in files:
        path = (source / item['path']).resolve()
        if source.resolve() not in path.parents or path.suffix != '.parquet' or _sha_file(path) != item['sha256']:
            raise ValueError(f"unsafe or corrupt snapshot file: {item['path']}")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.medframeqa-', dir=out.parent))
    episodes, targets, provenance = [], [], []
    seen = set()
    try:
        (stage / 'artifacts/images').mkdir(parents=True)
        for item in files:
            for batch in pq.ParquetFile(source / item['path']).iter_batches(batch_size=32):
                for row in batch.to_pylist():
                    qid = row.get('question_id')
                    if not isinstance(qid, str) or not qid.strip() or qid in seen:
                        raise ValueError('rejected record: missing/duplicate question_id')
                    seen.add(qid)
                    eid = 'medframeqa-' + hashlib.sha256(qid.encode()).hexdigest()
                    question, options, answer = row.get('question'), row.get('options'), row.get('correct_answer')
                    if not isinstance(question, str) or not question.strip():
                        raise ValueError(f'rejected {eid}: empty question')
                    if (not isinstance(options, list) or not 2 <= len(options) <= 26
                            or any(not isinstance(o, str) or not o.strip() for o in options)
                            or len(set(options)) != len(options)):
                        raise ValueError(f'rejected {eid}: invalid/duplicate options')
                    labels = list(string.ascii_uppercase[:len(options)])
                    if answer not in labels:
                        raise ValueError(f'rejected {eid}: invalid reference label')
                    evidence, origins = [], []
                    for i in range(1, 6):
                        value = row.get(f'image_{i}')
                        if value is None:
                            continue
                        if not isinstance(value, dict) or not isinstance(value.get('bytes'), bytes):
                            raise ValueError(f'rejected {eid}: image_{i} must contain embedded bytes')
                        data = value['bytes']
                        with Image.open(BytesIO(data)) as image:
                            image.verify()
                            extension = {'JPEG': 'jpg', 'PNG': 'png', 'WEBP': 'webp'}.get(image.format)
                        if extension is None:
                            raise ValueError(f'rejected {eid}: unsupported image format')
                        sha = hashlib.sha256(data).hexdigest()
                        artifact = f'artifacts/images/{sha}.{extension}'
                        (stage / artifact).write_bytes(data)
                        evidence.append({'id': f'frame_{i}', 'type': 'image', 'file': artifact})
                        origins.append({'slot': i, 'sha256': sha})
                    if not 2 <= len(evidence) <= 5:
                        raise ValueError(f'rejected {eid}: expected 2–5 frames')
                    episodes.append({'id': eid, 'turns': [{'id': 't1', 'observation': question + '\n\n' +
                        '\n'.join(f'{label}. {option}' for label, option in zip(labels, options)), 'evidence': evidence}]})
                    targets.append({'id': eid, 'turns': {'t1': {'answer': answer, 'labels': labels}}})
                    provenance.append({'id': eid, 'question_id': qid, 'source_file': item['path'], 'images': origins})
        if not episodes:
            raise ValueError('no records imported')
        episodes.sort(key=lambda x: x['id']); targets.sort(key=lambda x: x['id']); provenance.sort(key=lambda x: x['id'])
        for name, rows in [('episodes', episodes), ('targets', targets), ('provenance', provenance)]:
            (stage / f'{name}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        _write_json(stage / 'dataset.json', {'schema': 'ama-dataset', 'name': 'medframeqa', 'splits': {'test': [r['id'] for r in episodes]}})
        _write_json(stage / 'eval.json', {'scorer': 'medframeqa_v1'})
        (stage / 'instructions.txt').write_text(INSTRUCTIONS)
        report = {'repository': REPOSITORY, 'revision': revision, 'source_split': 'test', 'files': files,
                  'n_imported': len(episodes), 'n_skipped': 0, 'policy': 'any invalid record aborts entire import; no output published'}
        _write_json(stage / 'import_report.json', report)
        errors = validate_dataset(stage)
        if errors:
            raise ValueError('; '.join(errors))
        stage.rename(out)
        return report
    except Exception as exc:
        shutil.rmtree(stage)
        raise ValueError(
            f'import aborted: validated={len(episodes)}, detected_failures=1, '
            f'unscanned_records=unknown; {exc}'
        ) from exc


def configure_cli(parser):
    pass


def import_from_cli(args):
    return import_medframeqa(args.source, args.out)


def score_medframeqa(dataset, decisions, *, histories=None):
    """Exact labels only; missing/conflicting submissions stay in the denominator."""
    from ..scorer import _rate
    per = {}
    correct = valid = strict = total = 0
    for ep in dataset.episodes:
        target = dataset.targets.get(ep.id)
        turns = []
        for turn in ep.turns:
            gold = target.turns.get(turn.id) if target else None
            if (not gold or gold.get('labels') not in [list(string.ascii_uppercase[:n]) for n in range(2, 27)]
                    or gold.get('answer') not in gold['labels']):
                raise ValueError(f'invalid MedFrameQA reference: {ep.id}/{turn.id}')
            rows = [r for r in decisions.get(ep.id, []) if r.get('turn_id') == turn.id]
            row = rows[0] if len(rows) == 1 else {}
            decision = row.get('decision') or {}
            answer = decision.get('answer') if isinstance(decision, dict) else None
            is_valid = isinstance(answer, str) and answer in gold['labels']
            hit = is_valid and answer == gold['answer']
            compliant = (row.get('output_validation') or {}).get('strict_compliance') is True
            total += 1; valid += is_valid; correct += hit; strict += compliant
            turns.append({'turn_id': turn.id, 'correct': bool(hit), 'valid_answer': is_valid, 'strict_output_compliance': compliant})
        per[ep.id] = {'turns': turns}
    return {'scorer': 'medframeqa_v1', 'per_episode': per, 'aggregate': {
        'answer_accuracy': _rate(correct, total), 'valid_answer_rate': _rate(valid, total),
        'strict_output_compliance': _rate(strict, total)}}


def cohort_identity(source):
    """Bind both visible data and references, including every image byte."""
    source = Path(source)
    names = ['dataset.json', 'episodes.jsonl', 'targets.jsonl', 'instructions.txt', 'eval.json', 'import_report.json', 'provenance.jsonl']
    names += sorted(str(p.relative_to(source)) for p in (source / 'artifacts').rglob('*') if p.is_file())
    return {name: _sha_file(source / name) for name in names}


def freeze_cohort(source, out, *, suite):
    """Explicit freezing step; prepare only consumes this ordered selection."""
    from ..data import load_dataset
    if suite not in {'sample', 'full'}:
        raise ValueError('suite must be sample or full')
    if Path(out).exists():
        raise FileExistsError(out)
    ds = load_dataset(source)
    ids = sorted(ds.info.splits['test'])
    if suite == 'sample' and len(ids) < 100:
        raise ValueError('sample needs at least 100 unique test questions')
    _write_json(Path(out), {'schema': 'ama-regression-cohort-v1', 'benchmark': 'medframeqa',
        'suite': suite, 'version': 'test-sha256-order-v1', 'scorer': 'medframeqa_v1',
        'episode_ids': ids[:100] if suite == 'sample' else ids,
        'selection': 'ascending SHA-256(question_id); first 100 for sample; all for full',
        'source_split': 'test', 'source_identity': cohort_identity(source)})
