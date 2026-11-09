"""Download only checksum-locked public package sources (before docker build)."""
import hashlib
import json
from pathlib import Path
import urllib.request

root = Path(__file__).parent
(root / 'vendor').mkdir(exist_ok=True)
for lock in ('sources.lock.json', 'debian.lock.json'):
    for row in json.loads((root / lock).read_text())['sources']:
        dest = root / 'vendor' / row['file']
        data = dest.read_bytes() if dest.exists() else urllib.request.urlopen(row['url'], timeout=60).read()
        if hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('checksum mismatch: ' + row['file'])
        dest.write_bytes(data)
