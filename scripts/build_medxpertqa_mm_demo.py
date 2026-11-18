"""Select the official dev questions at indices 0, 1, 4 from a verified AMA import.

Keeps image bytes unchanged and excludes unused images. No network access.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

from ama.data import load_dataset, validate_dataset
from ama.importers.medxpertqa_mm import write, cohort_identity

p = argparse.ArgumentParser(); p.add_argument('source', type=Path); p.add_argument('out', type=Path)
a = p.parse_args()
if a.out.exists():
    raise FileExistsError(a.out)
if validate_dataset(a.source):
    raise ValueError('invalid source')
ds = load_dataset(a.source)
ids = [ds.info.splits['dev'][i] for i in (0, 1, 4)]
a.out.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
    stage = Path(tmp) / 'demo'; stage.mkdir(); (stage / 'artifacts').mkdir()
    write(stage / 'dataset.json', {'schema': 'ama-dataset', 'name': 'medxpertqa-mm-demo', 'splits': {'dev': ids}})
    for name in ('episodes', 'targets', 'provenance'):
        rows = [json.loads(s) for s in (a.source / (name + '.jsonl')).read_text().splitlines()]
        (stage / (name + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows if r['id'] in ids))
    for name in ('eval.json', 'instructions.txt'):
        shutil.copyfile(a.source / name, stage / name)
    for ep in ds.episodes:
        if ep.id in ids:
            for e in ep.turns[0].evidence:
                if e.file:
                    shutil.copyfile(a.source / e.file, stage / e.file)
    write(stage / 'import_report.json', {'repository': 'TsinghuaC3I/MedXpertQA',
        'revision': '7e7c465a68eb2b866926bfa59c8c9d17a8daba65', 'selection': 'dev source indices 0,1,4 (zero-based); two single-image and one two-image question',
        'episode_ids': ids, 'source_import_report': json.loads((a.source / 'import_report.json').read_text())['files']})
    write(stage / 'checksums.json', cohort_identity(stage))
    if validate_dataset(stage):
        raise ValueError('invalid demo')
    stage.rename(a.out)
