#!/usr/bin/env python3
"""Verify the restricted findings100-v1 snapshot without inference or data changes."""
import argparse
import json
from pathlib import Path

from ama.data import load_dataset, validate_dataset
from ama.importers.mimic_cxr import digest, safe_path

LOCK_PATH = Path(__file__).resolve().parents[1] / 'datasets/mimic_cxr/findings100-v1.lock.json'


from ama.regression.snapshots import verify_snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        lock = json.loads(LOCK_PATH.read_text(encoding='utf-8'))
        result = verify_snapshot(args.dataset, args.manifest, lock)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'ERROR: {exc}\n')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
