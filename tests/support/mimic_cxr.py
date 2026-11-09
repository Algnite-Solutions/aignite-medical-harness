"""Shared synthetic helpers extracted without changing their behavior."""
import csv
import gzip
import json
import zipfile
from pathlib import Path
import pytest
from PIL import Image
from ama.cli import main
from ama.data import load_dataset, validate_dataset
from ama.importers.mimic_cxr import digest, import_mimic_cxr, parse_sections, reuse_mimic_cxr
from ama.importers.mimic_cxr_raw import prepare_raw

def csv_gz(path, fields, rows):
    with gzip.open(path, 'wt', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
