"""Fail closed unless pinned source and offline model bundle are installed."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from .core import REVISION, digest

def verify():
    dist = importlib.metadata.distribution('TotalSegmentator')
    direct = json.loads(dist.read_text('direct_url.json') or '{}')
    if direct.get('vcs_info',{}).get('commit_id') != REVISION:
        raise ValueError('unverified_totalsegmentator_revision')
    root = Path(os.environ['TOTALSEG_WEIGHTS_PATH'])
    for number in (850,851,852,589):
        if not any(root.glob(f'Dataset{number}_*/**/checkpoint_final.pth')):
            raise ValueError(f'missing_model_{number}')
    files = sorted(p for p in root.rglob('*') if p.is_file())
    if not files or not any(p.suffix == '.pth' for p in files):
        raise ValueError('missing_weights')
    fingerprint = hashlib.sha256(json.dumps([(str(p.relative_to(root)),digest(p)) for p in files]).encode()).hexdigest()
    from totalsegmentator.config import setup_totalseg, set_config_key
    setup_totalseg()
    set_config_key('send_usage_stats', False)
    return fingerprint
