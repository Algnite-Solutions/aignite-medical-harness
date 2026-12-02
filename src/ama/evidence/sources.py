"""Content addresses and the common evidence selector rules."""

from hashlib import file_digest, sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def pointer_get(value, pointer):
    if pointer == "":
        return value
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ValueError("invalid JSON Pointer")
    for token in pointer.split("/")[1:]:
        if re.search(r"~(?![01])", token):
            raise ValueError("invalid JSON Pointer escape")
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(value, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                raise ValueError("invalid JSON array index")
            value = value[int(token)]
        elif isinstance(value, dict):
            value = value[token]
        else:
            raise ValueError("cannot descend into a scalar")
    return value


def json_value(raw, pointer, row=None):
    if row is None:
        return pointer_get(json.loads(raw), pointer)
    if type(row) is not int or row < 1:
        raise ValueError("JSONL row must be a one-based line number")
    return pointer_get(json.loads(raw.splitlines()[row - 1]), pointer)


class BlobStore:
    def __init__(self, root):
        self.root = Path(root) / "blobs"

    def put(self, data):
        digest = sha256(data).hexdigest()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = self.root / digest
        if not path.exists():
            try:
                with path.open("xb") as stream:
                    stream.write(data)
            except FileExistsError:
                pass
        return digest

    def get(self, digest):
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("invalid blob identifier")
        path = self.root / digest
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError("unsafe blob path")
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError("blob version mismatch")
        return data

    def json(self, value):
        return self.put(canonical(value))

    def put_file(self, path, expected):
        if not isinstance(expected, str) or not re.fullmatch(r"[a-f0-9]{64}", expected):
            raise ValueError("invalid blob identifier")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        destination = self.root / expected
        if destination.exists():
            self.check(expected)
            return expected
        with NamedTemporaryFile(dir=self.root, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                with Path(path).open("rb") as source:
                    digest = sha256()
                    while chunk := source.read(1024 * 1024):
                        digest.update(chunk)
                        stream.write(chunk)
                stream.close()
                if digest.hexdigest() != expected:
                    raise ValueError("input differs from the staged version")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        return expected

    def check(self, digest):
        if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError("invalid blob identifier")
        path = self.root / digest
        if self.root.is_symlink() or path.is_symlink():
            raise ValueError("unsafe blob path")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("blob version mismatch")
        return path


def material(store, data, *, identity, selector, media="text/plain", **metadata):
    return {
        "material_id": identity,
        "sha256": store.put(data),
        "media": media,
        "selector": selector,
        **metadata,
    }


def image_size(raw):
    from PIL import Image

    with Image.open(BytesIO(raw)) as image:
        return list(image.size)


def stable_id(source):
    key = {key: source[key] for key in ("material_id", "sha256", "selector")}
    return "ev_" + sha256(canonical(key)).hexdigest()


def resolve_source(store, source):
    selector = source["selector"]
    try:
        raw = store.get(source["sha256"])
        if source.get("pdf_sha256"):
            store.check(source["pdf_sha256"])
        original = store.get(source["original_image_sha256"]) if source.get("original_image_sha256") else None
    except FileNotFoundError:
        return {**source, "status": "upstream_missing"}
    except OSError:
        return {**source, "status": "upstream_inaccessible"}
    except ValueError:
        return {**source, "status": "version_mismatch"}
    try:
        kind = selector["kind"]
        if kind == "jsonl":
            value = json_value(raw, selector["pointer"], selector["row"])
        elif kind in {"json", "record", "pdf_table"}:
            obj = json.loads(raw)
            if kind == "record":
                rows = pointer_get(obj, selector["records"])
                matches = [row for row in rows if isinstance(row, dict)
                           and row.get(selector["id_field"]) == selector["record_id"]]
                if len(matches) > 1:
                    return {**source, "status": "ambiguous"}
                obj, = matches
            value = pointer_get(obj, selector["pointer"])
            if kind == "pdf_table":
                if not source.get("pdf_sha256") or not _page(selector) or not selector.get("header"):
                    raise ValueError("PDF table position requires a page and header")
                if pointer_get(obj, selector["header_pointer"]) != selector["header"]:
                    raise ValueError("PDF table header mismatch")
        elif kind in {"text", "pdf_text", "pdf_ocr"}:
            body = raw.decode()
            start, end = selector["start"], selector["end"]
            if not 0 <= start < end <= len(body):
                raise ValueError("invalid text range")
            value = body[start:end]
            prefix, suffix = selector.get("prefix", ""), selector.get("suffix", "")
            if (value != selector["quote"] or not body[:start].endswith(prefix)
                    or not body[end:].startswith(suffix)):
                raise ValueError("text context mismatch")
            if kind in {"pdf_text", "pdf_ocr"} and (not source.get("pdf_sha256") or not _page(selector)):
                raise ValueError("missing PDF page mapping")
            if kind == "pdf_ocr":
                _region(selector["region"], selector["page_size"])
        elif kind == "image":
            size = image_size(raw)
            if size != selector["size"]:
                raise ValueError("image dimensions mismatch")
            region = selector.get("region", [0, 0, *size])
            _region(region, size)
            value = {"size": size, "region": region}
            if "to_original" in selector:
                if original is None:
                    return {**source, "status": "upstream_missing", "value": value}
                value["original_region"] = _map_region(region, selector["to_original"], image_size(original))
        elif kind == "claim":
            # A recorded claim used as evidence: its text and the evidence it carries.
            value = json.loads(raw)
            if (not isinstance(value, dict) or set(value) != {"claim", "evidence_ids"}
                    or value["evidence_ids"] != source.get("derived_from")):
                raise ValueError("claim evidence does not match its record")
        elif kind == "whole":
            value = raw.decode() if source["media"].startswith("text/") else {"bytes": len(raw)}
        else:
            raise ValueError("unsupported selector")
    except (TypeError, KeyError, IndexError, ValueError, OSError, ImportError):
        return {**source, "status": "selector_mismatch"}
    return {**source, "status": source.get("resolution", "resolved"), "value": value}


def _page(selector):
    return type(selector.get("page")) is int and selector["page"] >= 1


def _region(region, size):
    left, top, right, bottom = region
    width, height = size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("region out of bounds")


def _map_region(region, transform, original_size):
    a, b, c, d, e, f = transform
    if not all(math.isfinite(value) for value in transform) or a * e == b * d:
        raise ValueError("invalid image transform")
    left, top, right, bottom = region
    corners = [(a * x + b * y + c, d * x + e * y + f) for x in (left, right) for y in (top, bottom)]
    xs, ys = zip(*corners)
    result = [min(xs), min(ys), max(xs), max(ys)]
    _region(result, original_size)
    return result
