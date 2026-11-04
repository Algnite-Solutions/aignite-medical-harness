import csv
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import zipfile

import pytest

from ama.medheb_preparation import audit_catalog, inventory, stage

DICOM = 'aaaaaaaa-bbbbbbbb-cccccccc-dddddddd-eeeeeeee'
RELATIVE = f'files/p10/p10000001/s50000001/{DICOM}.jpg'
CONTENT = b'synthetic-query-bytes'
SHA = hashlib.sha256(CONTENT).hexdigest()


def sources(tmp_path, zipped=False):
    raw, previous = tmp_path / 'raw', tmp_path / 'previous'
    raw.mkdir(); previous.mkdir()
    for filename, fields, row in [
        ('metadata', ['dicom_id', 'subject_id', 'study_id'], [DICOM, '10000001', '50000001']),
        ('split', ['dicom_id', 'subject_id', 'study_id', 'split'], [DICOM, '10000001', '50000001', 'test']),
    ]:
        with gzip.open(raw / f'mimic-cxr-2.0.0-{filename}.csv.gz', 'wt', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(fields); writer.writerow(row)
    if zipped:
        (raw / 'files').mkdir()
        with zipfile.ZipFile(raw / 'files/p10.zip', 'w') as archive:
            archive.writestr(RELATIVE.removeprefix('files/'), CONTENT)
    else:
        path = raw / RELATIVE
        path.parent.mkdir(parents=True); path.write_bytes(CONTENT)
    lookup = tmp_path / 'old_lookup.json'
    lookup.write_text('{}')
    inv = tmp_path / 'inventory.json'
    inv.write_text(json.dumps({'schema_version': 1, 'episodes': 1, 'images': [
        {'episode_id': 'synthetic', 'image_id': 'image-' + DICOM, 'dicom_id': DICOM, 'sha256': SHA}]}))
    return raw, previous, lookup, inv


@pytest.mark.parametrize('zipped', [False, True])
def test_stage_verifies_original_bytes_and_is_resumable_without_source_writes(tmp_path, zipped):
    raw, previous, lookup, inv = sources(tmp_path, zipped)
    source_before = {str(p): p.read_bytes() for p in raw.rglob('*') if p.is_file()}
    kwargs = dict(raw_root=raw, existing_source=previous, existing_lookup=lookup, output=tmp_path / 'ssd')
    assert stage(inv, **kwargs)['copied_images'] == 1
    assert (tmp_path / 'ssd' / RELATIVE).read_bytes() == CONTENT
    assert stage(inv, **kwargs)['reused_images'] == 1
    assert json.loads((tmp_path / 'ssd/query_lookup.json').read_text()) == {SHA: RELATIVE}
    assert source_before == {str(p): p.read_bytes() for p in raw.rglob('*') if p.is_file()}
    assert lookup.read_text() == '{}'


def test_checksum_mismatch_never_publishes_a_mapping(tmp_path):
    raw, previous, lookup, inv = sources(tmp_path)
    (raw / RELATIVE).write_bytes(b'wrong bytes')
    out = tmp_path / 'ssd'
    with pytest.raises(ValueError, match='differ'):
        stage(inv, raw_root=raw, existing_source=previous, existing_lookup=lookup, output=out)
    assert not (out / RELATIVE).exists() and not (out / 'query_lookup.json').exists()


def test_staging_cannot_write_into_read_only_source_trees(tmp_path):
    raw, previous, lookup, inv = sources(tmp_path)
    with pytest.raises(ValueError, match='separate SSD'):
        stage(inv, raw_root=raw, existing_source=previous, existing_lookup=lookup, output=raw / 'prepared')


def test_previous_query_mappings_are_preserved(tmp_path):
    raw, previous, lookup, inv = sources(tmp_path)
    old_relative = RELATIVE.replace(DICOM, 'ffffffff-ffffffff-ffffffff-ffffffff-ffffffff')
    old = previous / old_relative
    old.parent.mkdir(parents=True); old.write_bytes(b'old synthetic query')
    old_sha = hashlib.sha256(old.read_bytes()).hexdigest()
    lookup.write_text(json.dumps({old_sha: old_relative}))
    out = tmp_path / 'ssd'
    stage(inv, raw_root=raw, existing_source=previous, existing_lookup=lookup, output=out)
    assert json.loads((out / 'query_lookup.json').read_text()) == {SHA: RELATIVE, old_sha: old_relative}
    assert (out / old_relative).read_bytes() == old.read_bytes()


def test_inventory_reads_only_observation_images_and_rejects_escape(tmp_path, monkeypatch):
    root = tmp_path / 'dataset'; root.mkdir()
    image = root / 'query.jpg'; image.write_bytes(CONTENT)
    episode = {'id': 'synthetic', 'turns': [{'evidence': [
        {'id': 'image-' + DICOM, 'type': 'image', 'file': 'query.jpg'}]}]}
    (root / 'episodes.jsonl').write_text(json.dumps(episode) + '\n')
    (root / 'targets.jsonl').write_text('MUST NOT READ')
    original = Path.open
    def guarded(path, *args, **kwargs):
        assert path.name not in {'targets.jsonl', 'provenance.jsonl', 'eval.json'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded)
    result = inventory(root)
    assert result['images'][0]['sha256'] == SHA
    outside = tmp_path / 'outside.jpg'; outside.write_bytes(CONTENT)
    image.unlink(); image.symlink_to(outside)
    with pytest.raises(ValueError, match='in-dataset'):
        inventory(root)


def test_audit_finds_patient_hash_and_unsafe_split_leakage(tmp_path):
    inv = tmp_path / 'inventory.json'
    inv.write_text(json.dumps({'images': [{'patient_id': '10000001', 'sha256': SHA, 'source_split': 'test'}]}))
    db = tmp_path / 'catalog.sqlite3'
    with sqlite3.connect(db) as c:
        c.execute('create table items (source text, image_hash text, record text)')
        c.execute('insert into items values (?,?,?)', ('MIMIC-CXR-JPG', 'b'*64,
            json.dumps({'patient_id': 'other', 'split': 'train', 'usage_scope': 'train_reference'})))
    assert audit_catalog(inv, db)['passed'] is True
    with sqlite3.connect(db) as c:
        c.execute('insert into items values (?,?,?)', ('MIMIC-CXR-JPG', SHA,
            json.dumps({'patient_id': '10000001', 'split': 'test', 'usage_scope': 'train_reference'})))
    result = audit_catalog(inv, db)
    assert not result['passed']
    assert result['patient_overlap'] == result['image_hash_overlap'] == result['unsafe_reference_records'] == 1


def test_live_audit_checks_readiness_before_reading_dataset_or_sending_queries(tmp_path, monkeypatch):
    from ama import medheb_preparation as prep
    monkeypatch.setattr('ama.image_search_tools._configuration', lambda: ('http://127.0.0.1:1', 'synthetic'))
    class Unavailable:
        def open(self, *args, **kwargs):
            raise ConnectionRefusedError()
    monkeypatch.setattr(prep, 'build_opener', lambda *args: Unavailable())
    output = tmp_path / 'audit.json'
    with pytest.raises(ValueError, match='not ready; no batch queries sent'):
        prep.verify_live(tmp_path / 'not-read', output)
    assert not output.exists()
