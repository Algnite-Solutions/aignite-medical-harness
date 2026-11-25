#!/usr/bin/env python3
"""Rebuild the compact PMC-VQA test_clean article-licence index from pinned CSVs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

REVISION = "b56ae594f794867893143b337b4118a835794647"
OA_FILE = "oa_comm_use_file_list.csv"
OA_SHA256 = "7a56eef6527332d2eb47fffa1356ffe19548b8984823a533d174fd70bb38b86f"
SPLIT_SHA256 = "8523073108666b8f5231c3d40004a7b74a57381ea54ec9a3019edf1b33eab8f7"


def verify(path: Path, expected_sha256: str) -> None:
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"{path}: expected SHA-256 {expected_sha256}, found {actual}")


def article_index(source: Path) -> dict:
    split = source / "test_clean.csv"
    inventory = source / OA_FILE
    verify(split, SPLIT_SHA256)
    verify(inventory, OA_SHA256)
    with split.open(encoding="utf-8-sig", newline="") as stream:
        pmcids = {row["Figure_path"].split("_", 1)[0] for row in csv.DictReader(stream)}
    articles = {}
    with inventory.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pmcid = row["Accession ID"]
            if pmcid in pmcids:
                entry = {
                    "license": row["License"],
                    "citation": row["Article Citation"],
                    "pmid": row["PMID"],
                }
                if pmcid in articles and articles[pmcid] != entry:
                    raise ValueError(f"Conflicting entries for {pmcid} in {inventory}")
                articles[pmcid] = entry
    return {
        "source": {
            "url": f"https://huggingface.co/datasets/RadGenome/PMC-VQA/resolve/{REVISION}/{OA_FILE}",
            "revision": REVISION,
            "sha256": OA_SHA256,
        },
        "split_sha256": SPLIT_SHA256,
        "articles": dict(sorted(articles.items())),
        "missing_pmcids": sorted(pmcids.difference(articles)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory with both official CSVs")
    parser.add_argument("--out", type=Path, required=True, help="Output article-licenses.json path")
    args = parser.parse_args()
    index = article_index(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(index['articles'])} article licence records, {len(index['missing_pmcids'])} missing")


if __name__ == "__main__":
    main()
