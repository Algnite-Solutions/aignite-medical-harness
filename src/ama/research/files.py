"""Bounded descriptor-relative file access; no symlinks, FIFOs or path races."""
from __future__ import annotations

import hashlib
import json
import os
import stat
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from uuid import uuid4

SOURCE_LIMIT = 5 * 1024 * 1024
RESPONSE_LIMIT = 64 * 1024
SUBMISSION_LIMIT = 64 * 1024


def relative_name(value: str) -> tuple[str, ...]:
    if not isinstance(value, str) or not value or '\\' in value or '\x00' in value:
        raise ValueError('invalid relative file path')
    raw = value.split('/')
    if value.startswith('/') or any(p in {'', '.', '..'} for p in raw):
        raise ValueError('file path must be relative with no traversal')
    return tuple(raw)


@contextmanager
def parent_fd(root: Path, name: str, *, create=False):
    parts = relative_name(name)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        for part in parts[:-1]:
            if create:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=fd)
                except FileExistsError:
                    pass
            nxt = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = nxt
        yield fd, parts[-1]
    finally:
        os.close(fd)


def read_bytes(root: Path, name: str, *, source_limit=SOURCE_LIMIT, limit=RESPONSE_LIMIT,
               offset=0) -> tuple[bytes, int]:
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 0 <= limit <= SOURCE_LIMIT:
        raise ValueError('invalid read bounds')
    with parent_fd(root, name) as (parent, leaf):
        fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > source_limit:
                raise ValueError('expected regular file within source byte limit')
            data = os.pread(fd, limit, offset)
            if os.fstat(fd).st_size > source_limit:
                raise ValueError('file grew beyond source byte limit')
            return data, info.st_size
        finally:
            os.close(fd)


def write_bytes(root: Path, name: str, data: bytes, *, limit=SOURCE_LIMIT):
    if len(data) > limit:
        raise ValueError('write exceeds byte limit')
    with parent_fd(root, name, create=True) as (parent, leaf):
        temporary = '.ama-' + uuid4().hex
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, 'wb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            # Replacement never follows an existing leaf symlink.
            os.rename(temporary, leaf, src_dir_fd=parent, dst_dir_fd=parent)
        finally:
            try:
                os.unlink(temporary, dir_fd=parent)
            except FileNotFoundError:
                pass


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True) + '\n').encode()


def source_bytes(path: Path) -> bytes:
    # Traverse from the filesystem root, refusing symlinks in every component.
    absolute = path.absolute()
    return read_bytes(Path(absolute.anchor), str(absolute.relative_to(absolute.anchor)),
                      limit=SOURCE_LIMIT)[0]


def stage_file(source: Path, destination: Path, *, max_bytes: int, check_deadline=None) -> tuple[str, int]:
    """Stream a large approved dataset without loading it into model/host memory.

    Dataset staging has its own admission cap; the model read tool stays at 5 MiB.
    Source must remain unchanged during staging. Destination is newly created in
    the host-owned input directory before the sandbox is started.
    """
    if check_deadline is not None:
        check_deadline()
    absolute = source.absolute()
    with parent_fd(Path(absolute.anchor), str(absolute.relative_to(absolute.anchor))) as (parent, leaf):
        fd = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            before = os.fstat(fd)
            if not stat.S_ISREG(before.st_mode) or before.st_size > max_bytes:
                raise ValueError('input must be a regular file within staging admission limit')
            destination.parent.mkdir(parents=True, exist_ok=True)
            sha, total = hashlib.sha256(), 0
            with destination.open('xb') as out:
                while True:
                    if check_deadline is not None:
                        check_deadline()
                    chunk = os.read(fd, RESPONSE_LIMIT)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError('input exceeded staging admission limit')
                    sha.update(chunk)
                    out.write(chunk)
            after = os.fstat(fd)
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_size, after.st_mtime_ns, after.st_ctime_ns) or total != before.st_size:
                raise ValueError('input changed during staging')
            return sha.hexdigest(), total
        finally:
            os.close(fd)


def bounded_text(raw: bytes, budget=RESPONSE_LIMIT - 2048) -> str:
    """Bound encoded JSON text too (control chars and replacements can expand)."""
    text = raw.decode('utf-8', errors='replace')
    if len(json.dumps(text, ensure_ascii=False).encode()) <= budget:
        return text
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if len(json.dumps(text[:mid], ensure_ascii=False).encode()) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def is_appledouble(path: Path) -> bool:
    """Recognize only macOS metadata beside a real, nonsymlink file.

    NAS copies can create ._foo.py; Python never imports these binary sidecars.
    Arbitrary hidden files and spoofed metadata remain part of integrity checks.
    """
    original = path.with_name(path.name[2:]) if path.name.startswith('._') else None
    if (original is None or not original.is_file() or original.is_symlink()
            or not path.is_file() or path.is_symlink()):
        return False
    with path.open('rb') as stream:
        return stream.read(8) == bytes.fromhex('0005160700020000')


def python_sources(root: Path, *, recursive=False):
    paths = root.rglob('*.py') if recursive else root.glob('*.py')
    return sorted(path for path in paths if not is_appledouble(path))
