"""Prepare byte-identical MIMIC query copies on local SSD; source data stay read-only.

Inventory reads only released episode image files. Staging resolves DICOM IDs
against original metadata/split tables, verifies bytes, and preserves old queries.
Neither step reads targets or changes reference embeddings.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import time
import zipfile
from urllib.request import ProxyHandler, build_opener

PATH = re.compile(r'files/p\d{2}/p\d+/s\d+/[a-f0-9-]+\.jpg')
DICOM = re.compile(r'image-([a-f0-9]{8}(?:-[a-f0-9]{8}){4})')


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def under(root, relative):
    if not isinstance(relative, str) or PATH.fullmatch(relative) is None:
        raise ValueError('invalid prepared MIMIC relative path')
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('query path escapes its root')
    return path


def inventory(dataset_dir):
    root = Path(dataset_dir).resolve()
    images, episode_ids = [], set()
    with (root / 'episodes.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            episode = json.loads(line)
            if episode['id'] in episode_ids or len(episode['turns']) != 1:
                raise ValueError('query preparation requires unique single-turn episodes')
            episode_ids.add(episode['id'])
            current = []
            for evidence in episode['turns'][0].get('evidence', []):
                if evidence.get('type') != 'image':
                    continue
                match = DICOM.fullmatch(evidence['id'])
                relative = Path(evidence['file'])
                path = (root / relative).resolve()
                if not match or relative.is_absolute() or not path.is_relative_to(root) or not path.is_file():
                    raise ValueError('expected an in-dataset MIMIC image with image-DICOM-ID')
                current.append({'episode_id': episode['id'], 'image_id': evidence['id'],
                                'dicom_id': match[1], 'sha256': digest(path)})
            if not current:
                raise ValueError('episode has no visible image')
            images.extend(current)
    if not images:
        raise ValueError('empty query inventory')
    return {'schema_version': 1, 'episodes': len(episode_ids), 'images': images}


def stage(inventory_file, *, raw_root, existing_source, existing_lookup, output):
    raw, previous, out = map(lambda p: Path(p).resolve(), (raw_root, existing_source, output))
    if any(out.is_relative_to(p) or p.is_relative_to(out) for p in (raw, previous)):
        raise ValueError('output must be a separate SSD directory outside both read-only sources')
    request = json.loads(Path(inventory_file).read_text())
    images = request['images']
    wanted = {row['dicom_id'] for row in images}
    metadata, splits = {}, {}
    for filename, destination in [('mimic-cxr-2.0.0-metadata.csv.gz', metadata),
                                  ('mimic-cxr-2.0.0-split.csv.gz', splits)]:
        with gzip.open(raw / filename, 'rt', newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['dicom_id']
                if key in wanted:
                    if key in destination and destination[key] != row:
                        raise ValueError('ambiguous DICOM metadata')
                    destination[key] = row
    if wanted - metadata.keys() or wanted - splits.keys():
        raise ValueError('some query DICOM IDs are missing from original metadata/splits')
    lookup = json.loads(Path(existing_lookup).read_text())
    if not isinstance(lookup, dict) or any(re.fullmatch(r'[a-f0-9]{64}', key) is None for key in lookup):
        raise ValueError('invalid existing query lookup')
    out.mkdir(parents=True, exist_ok=True)
    copied = reused = 0

    def install(relative, expected, reader):
        nonlocal copied, reused
        dest = under(out, relative)
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError('existing SSD query checksum mismatch; refusing overwrite')
            reused += 1
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.name + '.partial')
        try:
            with reader() as src, temp.open('wb') as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            if digest(temp) != expected:
                raise ValueError('source bytes differ from expected query SHA256')
            temp.replace(dest)
            copied += 1
        finally:
            temp.unlink(missing_ok=True)

    # Keep every previously supported SHA mapping valid after switching /source.
    for index, (expected, relative) in enumerate(lookup.items(), 1):
        src = under(previous, relative)
        install(relative, expected, lambda src=src: src.open('rb'))
        if index % 100 == 0:
            print(json.dumps({'phase': 'preserving_queries', 'verified': index, 'total': len(lookup)}), flush=True)
    with ExitStack() as stack:
        archives = {}
        for image in images:
            key = image['dicom_id']
            meta, split = metadata[key], splits[key]
            if (meta['subject_id'], meta['study_id']) != (split['subject_id'], split['study_id']):
                raise ValueError('metadata/split identity mismatch')
            patient, study = meta['subject_id'], meta['study_id']
            if not patient.isdecimal() or not study.isdecimal():
                raise ValueError('non-numeric MIMIC identity')
            relative = f'files/p{patient[:2]}/p{patient}/s{study}/{key}.jpg'
            src = under(raw, relative)
            if src.is_file():
                reader = lambda src=src: src.open('rb')
            else:
                prefix = 'p' + patient[:2]
                if prefix not in archives:
                    archives[prefix] = stack.enter_context(zipfile.ZipFile(raw / 'files' / (prefix + '.zip')))
                archive = archives[prefix]
                member = relative.removeprefix('files/')
                info = archive.getinfo(member)
                if info.file_size > 128 * 1024**2:
                    raise ValueError('oversized image in source archive')
                reader = lambda archive=archive, member=member: archive.open(member)
            expected = image['sha256']
            if expected in lookup and lookup[expected] != relative:
                raise ValueError('query hash already resolves to a different identity')
            install(relative, expected, reader)
            lookup[expected] = relative
            image.update(image_path=relative, patient_id=patient, study_id=study, source_split=split['split'])
    summary = {'episodes': request['episodes'], 'images': len(images), 'query_lookup_entries': len(lookup),
               'copied_images': copied, 'reused_images': reused, 'checksums_verified': True}
    save(out / 'query_lookup.json', lookup)
    save(out / 'query_inventory.json', request)
    save(out / 'preparation.json', summary)
    return summary


def audit_catalog(inventory_file, catalog):
    images = json.loads(Path(inventory_file).read_text())['images']
    patients = sorted({row['patient_id'] for row in images})
    hashes = sorted({row['sha256'] for row in images})
    with sqlite3.connect('file:' + str(Path(catalog).resolve()) + '?mode=ro', uri=True) as db:
        base = " FROM items WHERE source='MIMIC-CXR-JPG'"
        total = db.execute('SELECT count(*)' + base).fetchone()[0]
        patient_overlap = db.execute('SELECT count(*)' + base + ' AND json_extract(record,\'$.patient_id\') IN ('
                                    + ','.join('?' for _ in patients) + ')', patients).fetchone()[0]
        hash_overlap = db.execute('SELECT count(*)' + base + ' AND image_hash IN ('
                                 + ','.join('?' for _ in hashes) + ')', hashes).fetchone()[0]
        unsafe = db.execute('SELECT count(*)' + base + " AND (json_extract(record,'$.split') IS NOT 'train'"
                            " OR json_extract(record,'$.usage_scope') IS NOT 'train_reference')").fetchone()[0]
    test_images = sum(row['source_split'] == 'test' for row in images)
    return {'gallery_records': total, 'query_images': len(images), 'query_patients': len(patients),
            'query_test_images': test_images, 'patient_overlap': patient_overlap,
            'image_hash_overlap': hash_overlap, 'unsafe_reference_records': unsafe,
            'passed': total > 0 and test_images == len(images) and patient_overlap == hash_overlap == unsafe == 0}



def verify_live(dataset_dir, output, top_k=3):
    """Exercise every visible image through the actual client and deployed API; no LLM."""
    from .image_search_tools import make_tools, _configuration
    from PIL import Image
    base, _ = _configuration()
    try:
        with build_opener(ProxyHandler({})).open(base + "/health", timeout=10) as response:
            health = json.load(response)
        if health.get("api_version") != 2 or health.get("gallery_size", 0) < 1:
            raise ValueError("incompatible service")
    except Exception:
        raise ValueError("retrieval service is not ready; no batch queries sent") from None
    root, output = Path(dataset_dir).resolve(), Path(output)
    inv = inventory(root)
    identity = hashlib.sha256(json.dumps(inv, sort_keys=True).encode()).hexdigest()
    state = json.loads(output.read_text()) if output.exists() else {"input_sha256": identity, "rows": []}
    if state["input_sha256"] != identity or state.get("top_k", top_k) != top_k:
        raise ValueError("live audit inputs differ; use a new output file")
    state.update(phase="running", top_k=top_k, episodes=inv["episodes"], expected_images=len(inv["images"]))
    expected = {(row["episode_id"], row["image_id"]): row for row in inv["images"]}
    lookup = json.loads(Path(os.environ["MEDHEB_QUERY_LOOKUP"]).read_text())
    completed = {(row["episode_id"], row["image_id"]) for row in state["rows"]}
    with (root / "episodes.jsonl").open() as stream:
        episodes = [json.loads(line) for line in stream if line.strip()]
    for episode in episodes:
        tool, = make_tools(root, episode["id"])
        for evidence in episode["turns"][0].get("evidence", []):
            if evidence.get("type") != "image":
                continue
            key = (episode["id"], evidence["id"])
            if key in completed:
                continue
            original = expected[key]
            relative = lookup.get(original["sha256"])
            started = time.monotonic()
            result = tool.invoke(json.dumps({"image_id": evidence["id"], "top_k": top_k,
                                            "dataset": "MIMIC-CXR-JPG", "modality": "xray"}))
            payload = json.loads(result.text)
            rows = payload.get("results", [])
            with Image.open(root / evidence["file"]) as image:
                rgb = image.convert("RGB")
                pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            patient = relative.split('/')[2][1:] if relative else None
            safe = bool(rows) and all(
                row.get("dataset") == "MIMIC-CXR-JPG" and row.get("split") == "train"
                and row.get("patient_id") != patient and row.get("image_sha256") != original["sha256"]
                and row.get("decoded_pixel_sha256") != pixels for row in rows)
            record = {"episode_id": episode["id"], "image_id": evidence["id"],
                      "query_sha256": original["sha256"], "passed": "error" not in payload and safe,
                      "error": payload.get("error"), "result_count": len(rows),
                      "seconds": round(time.monotonic() - started, 3)}
            state["rows"].append(record)
            state["updated_at"] = time.time()
            save(output, state)
            if payload.get("error") in {"transport_error", "unauthorized", "client_configuration"}:
                state.update(phase="stopped", passed=False)
                save(output, state)
                return {key: state[key] for key in ["phase", "episodes", "expected_images", "passed"]}
            if len(state["rows"]) % 10 == 0:
                print(json.dumps({"verified_images": len(state["rows"]), "expected": len(inv["images"])}), flush=True)
    state.update(phase="complete", passed=len(state["rows"]) == len(expected)
                 and all(row["passed"] for row in state["rows"]))
    save(output, state)
    return {key: state[key] for key in ["phase", "episodes", "expected_images", "passed"]}


def main(argv=None):
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    inv = sub.add_parser('inventory')
    inv.add_argument('dataset_dir', type=Path)
    inv.add_argument('--output', type=Path, required=True)
    staging = sub.add_parser('stage')
    staging.add_argument('inventory_file', type=Path)
    for name in ['raw-root', 'existing-source', 'existing-lookup', 'output']:
        staging.add_argument('--' + name, type=Path, required=True)
    audit = sub.add_parser('audit')
    audit.add_argument('inventory_file', type=Path)
    audit.add_argument('--catalog', type=Path, required=True)
    audit.add_argument('--output', type=Path, required=True)
    live = sub.add_parser('live')
    live.add_argument('dataset_dir', type=Path)
    live.add_argument('--output', type=Path, required=True)
    live.add_argument('--top-k', type=int, choices=range(1, 11), default=3)
    args = parser.parse_args(argv)
    if args.command == 'inventory':
        value = inventory(args.dataset_dir)
        save(args.output, value)
        print(json.dumps({'episodes': value['episodes'], 'images': len(value['images'])}))
    elif args.command == 'stage':
        print(json.dumps(stage(args.inventory_file, raw_root=args.raw_root, existing_source=args.existing_source,
                               existing_lookup=args.existing_lookup, output=args.output)))
    elif args.command == 'live':
        value = verify_live(args.dataset_dir, args.output, args.top_k)
        print(json.dumps(value))
        return 0 if value['passed'] else 1
    else:
        value = audit_catalog(args.inventory_file, args.catalog)
        save(args.output, value)
        print(json.dumps(value))
        return 0 if value['passed'] else 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
