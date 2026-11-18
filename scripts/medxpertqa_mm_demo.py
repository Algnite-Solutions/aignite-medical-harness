"""Offline demo check: fixed-A baseline through the standard runner and evaluator.

No target is read before inference. This measures plumbing, not model ability.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ama.cli import _eval_run
from ama.data import load_dataset, validate_dataset
from ama.runner import execute
from ama.regression.inputs import digest
import json
from tests.support.fakes import FakeModel

if __name__ == '__main__':
    source = Path(__file__).resolve().parents[1] / 'datasets/medxpertqa_mm_demo'
    errors = validate_dataset(source)
    if errors:
        raise ValueError(errors)
    checksums = json.loads((source / 'checksums.json').read_text())
    if any(digest(source / name) != expected for name, expected in checksums.items()):
        raise ValueError('demo checksum drift')
    ds = load_dataset(source)
    run = execute(source, FakeModel(*(json.dumps({'answer': {'choice': 'A'}, 'citations': [e.id for e in ep.turns[0].evidence],
        'reasoning_summary': 'Predefined fixed-A baseline for offline workflow verification.'}) for ep in ds.episodes)), runs_root=Path('runs'))
    raise SystemExit(_eval_run(run))
