"""Resolve upstream source locations for versioned structured input fields."""

import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile

from .sources import json_value, resolve_source


SCHEMA = "ama-input-origins-v1"


def _map(store, entry):
    value = json.loads(store.get(entry["origins_sha256"]))
    if (value["schema"] != SCHEMA or value["input_sha256"] != entry["sha256"]
            or value["format"] not in {"json", "jsonl"}):
        raise ValueError("origin map does not match the input version")
    return value


def describe_origins(store, entry):
    if not entry.get("origins_sha256"):
        return {"status": "not_recorded"}
    try:
        value = _map(store, entry)
        materials = [{"file": item["file"], "sha256": item["sha256"], "kind": item["kind"]}
                     for item in value["materials"].values()]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {"status": "missing_or_invalid_mapping"}
    return {"status": "recorded", "format": value["format"], "materials": materials}


def _snapshot(root, material):
    relative = PurePosixPath(material["file"])
    if (relative.is_absolute() or ".." in relative.parts or not relative.parts
            or "\\" in str(relative) or ":" in str(relative)):
        raise ValueError("invalid source file path")
    file = root.joinpath(*relative.parts).resolve(strict=True)
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError("source is outside the authorized directory")
    raw = file.read_bytes()
    if sha256(raw).hexdigest() != material["sha256"]:
        raise ValueError("upstream version mismatch")
    return raw


class _OriginalStore:
    def __init__(self, store, root, materials):
        self.store = store
        self.root = root
        self.materials = materials

    def get(self, digest):
        try:
            return self.store.get(digest)
        except FileNotFoundError:
            if self.root is None or digest not in self.materials:
                raise
            return _snapshot(self.root, self.materials[digest])

    def check(self, digest):
        self.get(digest)


def _table_values(raw, material, row_number):
    header_number = material["header_row"]
    if type(header_number) is not int or type(row_number) is not int or not 0 < header_number < row_number:
        raise ValueError("invalid table row number")
    if material["kind"] == "csv":
        reader = csv.reader(StringIO(raw.decode("utf-8-sig"), newline=""))
        for i, values in enumerate(reader, 1):
            if i == header_number:
                header = values
            if i == row_number:
                return header, values
        raise ValueError("CSV row unavailable")
    if material["kind"] == "xlsx":
        from openpyxl import load_workbook

        book = load_workbook(BytesIO(raw), read_only=True, data_only=True)
        try:
            sheet = book[material["sheet"]]
            header, = sheet.iter_rows(min_row=header_number, max_row=header_number, values_only=True)
            values, = sheet.iter_rows(min_row=row_number, max_row=row_number, values_only=True)
            return header, values
        finally:
            book.close()
    raise ValueError("unsupported table type")


def _row_number(selector):
    number = selector["number"]
    if type(number) is not int or number < 1:
        raise ValueError("invalid original row")
    return number


def _table_origins(root, material, row, columns):
    base = {"file": material["file"], "sha256": material["sha256"], "kind": material["kind"],
            "row": _row_number(row), "header_row": material["header_row"]}
    if material.get("sheet"):
        base["sheet"] = material["sheet"]
    locations = ([{**base, "scope": "original_row_presence"}] if columns is None else
                 [{**base, "column": material["columns"][column], "column_name": column} for column in columns])
    if root is None:
        return [{**item, "status": "source_root_required"} for item in locations]
    try:
        raw = _snapshot(root, material)
    except FileNotFoundError:
        status = "upstream_missing"
    except OSError:
        status = "upstream_inaccessible"
    except ValueError:
        status = "version_mismatch"
    else:
        try:
            header, values = _table_values(raw, material, base["row"])
            if material.get("id_column"):
                index = material["columns"][material["id_column"]] - 1
                if header[index] != material["id_column"] or str(values[index]) != row["key"]:
                    raise ValueError("original record identity mismatch")
            for item in locations:
                if columns is not None:
                    index = item["column"] - 1
                    if index < 0 or header[index] != item["column_name"] or header.count(header[index]) != 1:
                        raise ValueError("original column header mismatch")
                    value = values[index]
                    item["value"] = value.isoformat() if hasattr(value, "isoformat") else value
                item["status"] = "resolved"
            return locations
        except ImportError:
            status = "reader_unavailable"
        except (ValueError, KeyError, TypeError, IndexError, OSError, csv.Error, BadZipFile):
            status = "selector_mismatch"
    return [{**{k: v for k, v in item.items() if k != "value"}, "status": status} for item in locations]


def locate_origins(store, entry, pointer, row=None, source_root=None, *, transform=None):
    if not entry.get("origins_sha256"):
        return {"status": "not_recorded"}
    try:
        value = _map(store, entry)
        if transform:
            value = transform(value)
        if (value["format"] == "jsonl") != (row is not None):
            raise ValueError("input row is required only for JSONL")
        field = json_value(store.get(entry["sha256"]), pointer, row)
        root = Path(source_root).resolve(strict=True) if source_root is not None else None
        record = str(row) if row is not None else ""
        origins = []
        for rule in value.get("tables", []):
            prefix = rule["prefix"]
            if not pointer.startswith(prefix + "/") or record not in rule["rows"]:
                continue
            name = pointer[len(prefix) + 1:]
            if "/" in name or re.search(r"~(?![01])", name):
                continue
            name = name.replace("~1", "/").replace("~0", "~")
            material = value["materials"][rule["material"]]
            columns = rule.get("columns")
            columns = columns.get(name, []) if columns is not None else [name] if name in material["columns"] else []
            if columns:
                origins.extend(_table_origins(root, material, rule["rows"][record], columns))
        for rule in value.get("row_inventories", []):
            if (not isinstance(field, str) or field not in rule["table_prefixes"]
                    or not re.fullmatch(re.escape(rule["prefix"]) + r"/(0|[1-9][0-9]*)", pointer)):
                continue
            prefix = rule["table_prefixes"][field]
            tables = [table for table in value.get("tables", []) if table["prefix"] == prefix and record in table["rows"]]
            if len(tables) > 1:
                return {"status": "ambiguous"}
            if tables:
                table, = tables
                origins.extend(_table_origins(root, value["materials"][table["material"]],
                                              table["rows"][record], None))
        for link in value.get("links", []):
            if link.get("row") == row and link["pointer"] == pointer:
                materials = {material["sha256"]: material for material in value["materials"].values()}
                source = link["source"]
                found = resolve_source(_OriginalStore(store, root, materials), source)
                if source["sha256"] in materials:
                    found["file"] = materials[source["sha256"]]["file"]
                    if root is None and found["status"] == "upstream_missing":
                        found["status"] = "source_root_required"
                origins.append(found)
    except FileNotFoundError:
        return {"status": "upstream_inaccessible"}
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {"status": "missing_or_invalid_mapping"}
    statuses = {part["status"] for part in origins}
    status = "not_mapped" if not statuses else next(iter(statuses)) if len(statuses) == 1 else "partial"
    return {"status": status, "row": row, "pointer": pointer, "sources": origins}
