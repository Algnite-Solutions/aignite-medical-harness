#!/usr/bin/env python3
"""Fetch original v1 images for the pinned PMC-VQA test_clean split using HTTP ranges."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile
import zlib


LOCK = Path(__file__).resolve().parents[1] / "benchmarks" / "pmc-vqa" / "source.lock.json"


def checked(data: bytes, expected: str, name: str) -> bytes:
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    return data


def save(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.close()
            tmp_path.replace(path)
        finally:
            tmp_path.unlink(missing_ok=True)


def download(url: str, span: tuple[int, int, int] | None = None) -> bytes:
    # Specify a distinct cache key per interval, including for the redirect at huggingface.co.
    headers = {"Accept-Encoding": "identity"}
    if span:
        start, stop, size = span
        url += f"?range={start}-{stop - 1}"
        headers["Range"] = f"bytes={start}-{stop - 1}"
    for attempt in range(6):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if span:
                    expected = f"bytes {start}-{stop - 1}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Missing or incorrect HTTP byte range {expected}")
                    data = response.read(stop - start + 1)
                    if len(data) != stop - start:
                        raise OSError(f"Incomplete HTTP range starting at {start}")
                    return data
                return response.read()
        except (OSError, URLError) as error:
            if isinstance(error, HTTPError) and error.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


@dataclass
class Member:
    info: zipfile.ZipInfo
    start: int
    stop: int


class ZipTail(io.BytesIO):
    """Expose a ZIP64 tail at its original offsets, without reserving the preceding 19 GB."""

    def __init__(self, data: bytes, start: int) -> None:
        super().__init__(data)
        self.start = start

    def tell(self) -> int:
        return self.start + super().tell()

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            offset -= self.start
        return self.start + super().seek(offset, whence)


def zip_members(tail: bytes, archive: dict, names: set[str]) -> list[Member]:
    offset = archive["central_directory_offset"]
    checked(tail[:archive["central_directory_size"]], archive["central_directory_sha256"], "central directory")
    with zipfile.ZipFile(ZipTail(tail, offset)) as zf:
        infos = sorted(zf.infolist(), key=lambda info: info.header_offset)
        members = []
        for i, info in enumerate(infos):
            if info.filename in names:
                stop = infos[i + 1].header_offset if i + 1 < len(infos) else offset
                members.append(Member(info, info.header_offset, stop))
    if len(members) != len(names) or {m.info.filename for m in members} != names:
        raise ValueError("Missing or duplicate requested image in the pinned ZIP")
    return members


def unpack_member(record: bytes, info: zipfile.ZipInfo) -> bytes:
    if record[:4] != b"PK\x03\x04":
        raise ValueError(f"Unexpected ZIP record for {info.filename}")
    name_len, extra_len = struct.unpack_from("<HH", record, 26)
    if record[30:30 + name_len].decode("utf-8") != info.filename:
        raise ValueError(f"ZIP local header filename differs for {info.filename}")
    start = 30 + name_len + extra_len
    packed = record[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(packed, wbits=-15)
    elif info.compress_type == zipfile.ZIP_STORED:
        data = packed
    else:
        raise ValueError(f"Unsupported ZIP compression for {info.filename}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"ZIP size or CRC mismatch for {info.filename}")
    return data


def fetch_missing(raw: Path, dataset: dict, base: str, names: set[str], hashes: dict[str, str], workers: int) -> None:
    archive = dataset["archive"]
    url = base + archive["path"]
    cache = raw / ".v1-zip-directory"
    directory_span = (archive["central_directory_offset"], archive["size"], archive["size"])
    tail = cache.read_bytes() if cache.exists() else download(url, directory_span)
    checked(tail, archive["directory_and_trailer_sha256"], cache.name)
    if not cache.exists():
        save(cache, tail)
    batches: list[list[Member]] = []
    for member in zip_members(tail, archive, names):
        if batches:
            group = batches[-1]
            gap = member.start - group[-1].stop
            if gap <= 65536 and member.stop - group[0].start <= 4 * 1024**2:
                group.append(member)
                continue
        batches.append([member])

    def fetch_batch(batch: list[Member]) -> None:
        start = batch[0].start
        packed = download(url, (start, batch[-1].stop, archive["size"]))
        for member in batch:
            name = member.info.filename
            data = unpack_member(packed[member.start - start:member.stop - start], member.info)
            checked(data, hashes[name], name)
            save(raw / name, data)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(fetch_batch, batch): len(batch) for batch in batches}
        count = 0
        for completed in as_completed(pending):
            completed.result()
            count += pending[completed]
            if count % 100 == 0 or count == len(names):
                print(f"Verified {count}/{len(names)} missing images", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("--workers must be between 1 and 32")
    dataset = json.loads(LOCK.read_text())["dataset"]
    base = f"https://huggingface.co/datasets/{dataset['repository']}/resolve/{dataset['revision']}/"
    raw = args.raw_dir
    annotations = dataset["annotations"]
    csv_path = raw / annotations["path"]
    data = csv_path.read_bytes() if csv_path.exists() else download(base + annotations["path"])
    checked(data, annotations["sha256"], annotations["path"])
    if not csv_path.exists():
        save(csv_path, data)
    rows = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    names = {"images/" + row["Figure_path"] for row in rows}
    images = dataset["images"]
    manifest = checked((LOCK.parent / images["manifest"]).read_bytes(), images["sha256"], images["manifest"])
    hashes = {}
    for line in manifest.decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    if names != set(hashes) or len(names) != images["count"]:
        raise ValueError("Pinned image manifest differs from CSV image names")
    missing = set()
    for name in sorted(names):
        path = raw / name
        if path.exists():
            checked(path.read_bytes(), hashes[name], name)
        else:
            missing.add(name)
    if missing:
        fetch_missing(raw, dataset, base, missing, hashes, args.workers)
    print(f"Verified {len(names)} original images and {annotations['path']} in {raw}")


if __name__ == "__main__":
    main()
