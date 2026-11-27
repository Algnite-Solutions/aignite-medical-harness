"""Build original row and column selectors for the locked HCC release."""

import csv
import json
from pathlib import Path

from .evidence.origins import SCHEMA
from .importers.hcc_source import EVENT_COL, INITIAL, LABS, SEQUENCES, _sha, audit_endpoint, clean, match_key, number


def _checked(root, name, digest):
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file() or _sha(path) != digest:
        raise ValueError("HCC original source version does not match the import lock")
    return path


def _columns(header):
    if any(not isinstance(name, str) or not name for name in header) or len(header) != len(set(header)):
        raise ValueError("invalid original table header")
    return {name: number for number, name in enumerate(header, 1)}


def hcc_row_inventories(mapping):
    """The importer constructs available_sequences from feature-row presence."""
    if "row_inventories" in mapping:
        return mapping
    prefixes = {seq: f"/features/{seq}" for seq in SEQUENCES}
    declared = {(table["prefix"], table["material"]) for table in mapping.get("tables", [])}
    if not all((prefix, seq) in declared and mapping["materials"][seq]["file"].startswith(
            "raw/hcc-prognosis/radiomics/") for seq, prefix in prefixes.items()):
        return mapping
    return {**mapping, "row_inventories": [{"prefix": "/available_sequences", "table_prefixes": prefixes}]}


def build_origin_maps(source, source_root, target, cohort=None):
    """Recover exact selectors from the verified raw files and private import index."""
    from openpyxl import load_workbook

    root = Path(source_root).resolve(strict=True)
    workbook_path = "incoming/HCC多组学数据/临床数据.xlsx"
    radiomics = "raw/hcc-prognosis/radiomics/20261104-v1"
    baseline_path = radiomics + "/baseline.csv"
    upstream = json.loads((source / "import_report.json").read_bytes())["source_sha256"]
    if upstream != json.loads((source / "split-lock.json").read_bytes())["source_sha256"]:
        raise ValueError("HCC source version locks disagree")
    workbook = _checked(root, workbook_path, upstream["clinical"])
    baseline = _checked(root, baseline_path, upstream["baseline"])
    tracks = {"target": [("", json.loads(target.read_bytes()))]}
    if cohort:
        with cohort.open(encoding="utf-8") as stream:
            tracks["cohort"] = [(str(i), json.loads(line)) for i, line in enumerate(stream, 1)]
    expected = {row["id"]: row for track in tracks.values() for _, row in track}
    if len(expected) != sum(map(len, tracks.values())):
        raise ValueError("HCC target and cohort identities overlap")
    with (source / "private/identity-index.jsonl").open(encoding="utf-8") as stream:
        entries = [row for line in stream if (row := json.loads(line))["episode_id"] in expected]
    by_source = {row["source_id"]: row["episode_id"] for row in entries}
    by_legacy = {row["legacy_patient_id"]: row["episode_id"] for row in entries}
    if len(entries) != len(expected) or len(by_source) != len(expected) or len(by_legacy) != len(expected):
        raise ValueError("HCC original record mapping is missing or ambiguous")
    materials, locations, clinical = {}, {}, {}
    book = load_workbook(workbook, read_only=True, data_only=True)
    try:
        sheet = book.active
        values = sheet.values
        next(values)
        header = tuple(next(values))
        materials["clinical"] = {"file": workbook_path, "sha256": upstream["clinical"], "kind": "xlsx",
                                 "sheet": sheet.title, "header_row": 2, "columns": _columns(header),
                                 "id_column": "ID"}
        for i, fields in enumerate(values, 3):
            key = str(fields[0])
            if key not in by_source:
                continue
            eid = by_source[key]
            row = dict(zip(header, fields))
            if (eid in clinical
                    or {name: clean(row.get(name)) for name in INITIAL + LABS} != expected[eid]["clinical"]
                    or ("endpoint" in expected[eid] and audit_endpoint(row) != expected[eid]["endpoint"])):
                raise ValueError("HCC original clinical row differs from the frozen input")
            clinical[eid] = row
            locations.setdefault("clinical", {})[eid] = {"number": i, "key": key}
    finally:
        book.close()
    if clinical.keys() != expected.keys():
        raise ValueError("HCC source workbook lacks a mapped clinical row")
    verified = set()
    with baseline.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            eid = by_legacy.get(row["patient_id"])
            if eid is None:
                continue
            if eid in verified or match_key(row) != match_key(clinical[eid]):
                raise ValueError("HCC original baseline row is ambiguous or misaligned")
            verified.add(eid)
    if verified != expected.keys():
        raise ValueError("HCC baseline mapping is incomplete")
    for seq in SEQUENCES:
        label = f"{radiomics}/features/tumor_{seq.replace('-', '_')}_rad_features.csv"
        fingerprint = upstream["features"][seq]
        file = _checked(root, label, fingerprint)
        rows = locations[seq] = {}
        with file.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            materials[seq] = {"file": label, "sha256": fingerprint, "kind": "csv", "header_row": 1,
                              "columns": _columns(reader.fieldnames), "id_column": "patient_id"}
            for i, row in enumerate(reader, 2):
                key = row.pop("patient_id")
                eid = by_legacy.get(key)
                if eid is None:
                    continue
                if eid in rows or {name: number(v) for name, v in row.items()} != expected[eid]["features"].get(seq):
                    raise ValueError("HCC original MRI feature row differs from the frozen input")
                rows[eid] = {"number": i, "key": key}
        if rows.keys() != {eid for eid, row in expected.items() if seq in row["features"]}:
            raise ValueError("HCC original MRI feature row is missing")
    endpoint = ["RFS_time", "RFS_status", "OS_time", "OS_status", EVENT_COL]
    maps = {}
    for group, records in tracks.items():
        row_ids = {row["id"]: index for index, row in records}
        tables = [{"prefix": prefix, "material": kind,
                   "rows": {row_ids[eid]: location for eid, location in locations[kind].items() if eid in row_ids}}
                  for prefix, kind in [("/clinical", "clinical"), *[(f"/features/{seq}", seq) for seq in SEQUENCES]]]
        if group == "cohort":
            tables.append({**tables[0], "prefix": "/endpoint",
                           "columns": {"time_days": ["RFS_time"], **{field: endpoint for field in
                                       ("valid", "event", "known_730d", "outcome_730d")}}})
        file = target if group == "target" else cohort
        maps[file.name] = hcc_row_inventories({
            "schema": SCHEMA, "input_sha256": _sha(file), "materials": materials,
            "format": "json" if group == "target" else "jsonl", "tables": tables})
    return maps
