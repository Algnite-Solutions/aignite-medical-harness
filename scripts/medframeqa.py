"""Freeze an explicit local MedFrameQA cohort; never contacts a model."""
import argparse
from pathlib import Path

from ama.importers.medframeqa import freeze_cohort

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--suite', choices=['sample', 'full'], required=True)
    args = parser.parse_args()
    freeze_cohort(args.source, args.out, suite=args.suite)
