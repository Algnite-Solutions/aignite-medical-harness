import json

import pytest

from ama.importers.hcc_source import _sha
from scripts.hcc_grounding import lock_cohorts


def put(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def test_lock_hcc_grounding_preserves_frozen_formal_and_paired_historical_cases(tmp_path):
    source, archive = tmp_path / 'source', tmp_path / 'archive'
    ids = [f'hcc-{number:024x}' for number in range(85)]
    split = {'validation_ids': ids, 'previous17_ids': ids[:17], 'smoke_id': ids[0]}
    put(source, 'split-lock.json', split)
    cohort = put(source, 'research/cohort.jsonl', {'cohort_fixture': True})
    files = {'research/cohort.jsonl': _sha(cohort)}
    for episode in ids[:17]:
        target_name = f'research/targets/{episode}.json'
        files[target_name] = _sha(put(source, target_name, {'id': episode}))
        for condition in ('paper_code', 'target_only'):
            run = archive / condition / episode
            put(run, 'manifest.json', {'episode_ids': [episode]})
            put(run, 'research/job/sealed/identity.json', {'episode_id': episode})
            staged = run / 'research/job/input'
            target = put(staged, 'cohort/target.json', {'id': episode})
            inputs = {'cohort/target.json': _sha(target)}
            if condition == 'paper_code':
                ref = put(staged, 'cohort/reference-paper.txt', {'paper_fixture': True})
                inputs['cohort/reference-paper.txt'] = _sha(ref)
                inputs['cohort/cohort.jsonl'] = _sha(put(staged, 'cohort/cohort.jsonl', {'cohort_fixture': True}))
            put(staged, 'bundle.json', {'files': inputs})
    put(source, 'data-lock.json', {'validation_ids': ids, 'research_count': 369, 'files': files})
    lock, references = lock_cohorts(source, archive)
    assert [case['episode'] for case in lock['formal']] == ids[17:20]
    assert {(case['episode'], case['condition']) for case in lock['historical']} == {
        (episode, condition) for episode in ids[:17] for condition in ('paper_code', 'target_only')
    }
    assert lock['reference_hashes'] == {'paper.txt': _sha(references['paper.txt'])}
    put(archive / 'target_only' / ids[0], 'research/job/input/cohort/target.json', {'id': ids[1]})
    with pytest.raises(ValueError, match='input hash/path drift'):
        lock_cohorts(source, archive)


def test_hcc_original_cells_follow_target_and_cohort_rows(tmp_path):
    from openpyxl import Workbook

    from ama.evidence.origins import locate_origins
    from ama.evidence.sources import BlobStore
    from ama.hcc_origins import build_origin_maps, hcc_row_inventories
    from ama.importers.hcc_source import EVENT_COL, INITIAL, LABS, MATCH_FIELDS, SEQUENCES, audit_endpoint

    nas, source = tmp_path / "nas", tmp_path / "release"
    raw = nas / "raw/hcc-prognosis/radiomics/20261104-v1"
    (raw / "features").mkdir(parents=True)
    xlsx = nas / "incoming/HCC多组学数据/临床数据.xlsx"
    xlsx.parent.mkdir(parents=True)
    book = Workbook()
    book.active.title = "Clinical"
    header = ["ID", *dict.fromkeys((*INITIAL, *LABS, *MATCH_FIELDS,
                                    "RFS_time", "OS_time", "RFS_status", "OS_status", EVENT_COL))]
    raw_rows = [{"ID": i, "Age": 50 + i, "RFS_time": 900, "OS_time": 950,
                 "RFS_status": 0, "OS_status": 0} for i in (1, 2)]
    book.active.append(["source"])
    book.active.append(header)
    for row in raw_rows:
        book.active.append([row.get(name) for name in header])
    book.save(xlsx)
    baseline = raw / "baseline.csv"
    baseline.write_text("patient_id,Age\nlegacy-1,51\nlegacy-2,52\n", encoding="utf-8")
    hashes = {"clinical": _sha(xlsx), "baseline": _sha(baseline), "features": {}}
    for sequence in SEQUENCES:
        feature = raw / "features" / f"tumor_{sequence.replace('-', '_')}_rad_features.csv"
        feature.write_text("patient_id,entropy\nlegacy-2,3.4\nlegacy-1,1.2\n", encoding="utf-8")
        hashes["features"][sequence] = _sha(feature)
    put(source, "import_report.json", {"source_sha256": hashes})
    put(source, "split-lock.json", {"source_sha256": hashes})
    private = source / "private"
    private.mkdir()
    (private / "identity-index.jsonl").write_text("".join(
        json.dumps({"episode_id": f"case-{i}", "source_id": str(i), "legacy_patient_id": f"legacy-{i}"}) + "\n"
        for i in (1, 2)), encoding="utf-8")
    rows = [{"id": f"case-{i}", "clinical": {name: row.get(name) for name in INITIAL + LABS},
             "features": {sequence: {"entropy": value} for sequence in SEQUENCES},
             "available_sequences": list(SEQUENCES)}
            for i, row, value in zip((1, 2), raw_rows, (1.2, 3.4))]
    target = put(source, "target.json", rows[0])
    cohort = source / "cohort.jsonl"
    cohort.write_text(json.dumps({**rows[1], "endpoint": audit_endpoint(raw_rows[1])}) + "\n", encoding="utf-8")
    maps = build_origin_maps(source, nas, target, cohort)
    store = BlobStore(tmp_path / "evidence")
    target_entry = {"sha256": store.put(target.read_bytes()), "origins_sha256": store.json(maps[target.name])}
    cohort_entry = {"sha256": store.put(cohort.read_bytes()), "origins_sha256": store.json(maps[cohort.name])}

    age, = locate_origins(store, target_entry, "/clinical/Age", source_root=nas)["sources"]
    assert (age["sheet"], age["row"], age["column"], age["value"]) == ("Clinical", 3, 3, 51)
    for sequence in SEQUENCES:
        ptr = f"/features/{sequence}/entropy"
        cell, = locate_origins(store, target_entry, ptr, source_root=nas)["sources"]
        assert (cell["row"], cell["column"], cell["value"]) == (3, 2, "1.2")
        cell, = locate_origins(store, cohort_entry, ptr, row=1, source_root=nas)["sources"]
        assert (cell["row"], cell["column"], cell["value"]) == (2, 2, "3.4")
    scan, = locate_origins(store, target_entry, "/available_sequences/0", source_root=nas)["sources"]
    assert (scan["scope"], scan["row"], scan["status"]) == ("original_row_presence", 3, "resolved")
    assert scan["file"].endswith("/tumor_DWI_rad_features.csv")
    assert "column" not in scan
    previous = {k: v for k, v in maps[target.name].items() if k != "row_inventories"}
    legacy = {**target_entry, "origins_sha256": store.json(previous)}
    backfilled, = locate_origins(store, legacy, "/available_sequences/0", source_root=nas,
                                 transform=hcc_row_inventories)["sources"]
    assert backfilled == scan
    endpoint, = locate_origins(store, cohort_entry, "/endpoint/time_days", row=1, source_root=nas)["sources"]
    assert (endpoint["row"], endpoint["column_name"], endpoint["value"]) == (4, "RFS_time", 900)
    xlsx.write_bytes(b"replacement workbook")
    assert locate_origins(store, target_entry, "/clinical/Age", source_root=nas)["status"] == "version_mismatch"
