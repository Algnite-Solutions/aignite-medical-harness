"""Entirely synthetic spreadsheet/radiomics source for HCC lifecycle tests."""
import csv
import hashlib
import hmac
from pathlib import Path

from openpyxl import Workbook

from ama.importers.hcc_prognosis import build, PROTOCOL, SPLIT_SCHEMA
from ama.importers.hcc_source import INITIAL, LABS, SEQUENCES, _sha, _json


def source_fixture(root, patients=90):
    root = Path(root); root.mkdir(parents=True)
    radiomics = root / 'radiomics'; (radiomics / 'features').mkdir(parents=True)
    secret = b'synthetic-identity-key-only-00000000'
    key = root / 'identity.bin'; key.write_bytes(secret)
    rows = []
    for i in range(patients):
        row = {name: None for name in INITIAL + LABS}
        row.update(ID=f'SYNTHETIC-{i:03}', pathology='HCC', Age=i + 20 if patients == 90 else 20 + i % 60, Gender='Male',
            HBV='Yes', Cirrhosis='No', AFP=i + 1, Tumor_size=2, T='T1a', MVI='M0', Grade='Low',
            RFS_status=int(i % 3 == 0), RFS_time=100 if i % 3 == 0 else 400 if i % 3 == 1 else 900,
            OS_status=0, OS_time=1000,
            **{'复发事件：原位复发、肝内转移、肝外转移、死亡': '肝内转移' if i % 3 == 0 else None})
        rows.append(row)
    clinical = root / 'clinical.xlsx'
    book = Workbook(); sheet = book.active
    fields = ['ID', *[key for key in rows[0] if key != 'ID']]
    sheet.append(['Synthetic HCC source']); sheet.append(fields)
    for row in rows: sheet.append([row.get(key) for key in fields])
    book.save(clinical)
    with (radiomics / 'baseline.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['patient_id', *fields])
        writer.writeheader()
        writer.writerows({'patient_id': f'S{i}', **row} for i, row in enumerate(rows))
    for index, sequence in enumerate(SEQUENCES):
        path = radiomics / 'features' / ('tumor_' + sequence.replace('-', '_') + '_rad_features.csv')
        with path.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['patient_id', 'original_firstorder_Mean'])
            writer.writeheader()
            writer.writerows({'patient_id': f'S{i}', 'original_firstorder_Mean': i + index / 10}
                             for i in range(patients - 1) if i < patients - 3 or index < 3)
    ids = ['hcc-' + hmac.new(secret, row['ID'].encode(), hashlib.sha256).hexdigest()[:24] for row in rows]
    lock = root / 'split.json'
    _json(lock, {'schema': SPLIT_SCHEMA, 'protocol': PROTOCOL, 'data_class': 'synthetic',
        'eligible_ids': sorted(ids), 'validation_ids': sorted(ids[:85]), 'research_ids': sorted(ids[85:]),
        'previous17_ids': sorted(ids[:17]), 'smoke_id': ids[0], 'source_sha256': {
            'clinical': _sha(clinical), 'baseline': _sha(radiomics / 'baseline.csv'),
            'features': {s: _sha(radiomics / 'features' / ('tumor_' + s.replace('-', '_') + '_rad_features.csv'))
                         for s in SEQUENCES}}})
    return {'clinical': clinical, 'radiomics': radiomics, 'key': key, 'lock': lock, 'ids': ids}


def imported(root, patients=90):
    paths = source_fixture(Path(root) / 'raw', patients=patients)
    out = Path(root) / 'imported'
    build(paths['clinical'], paths['radiomics'], out, identity_key=paths['key'], split_lock=paths['lock'])
    return out, paths
