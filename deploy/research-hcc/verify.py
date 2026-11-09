"""Validate every build input and the requested library versions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root = Path(__file__).parent
if sys.argv[1] == 'sources':
    for lock in ('sources.lock.json', 'debian.lock.json'):
        for row in json.loads((root / lock).read_text())['sources']:
            assert hashlib.sha256((root / 'vendor' / row['file']).read_bytes()).hexdigest() == row['sha256'], row['file']
else:
    expected = {'SNFtool': '2.3.1', 'survival': '3.5.3', 'jsonlite': '1.8.4',
                'dplyr': '1.0.10', 'stringr': '1.5.0', 'readr': '2.1.4',
                'Matrix': '1.5.3', 'limma': '3.54.1', 'ExPosition': '2.11.0',
                'alluvial': '0.1.2', 'prettyGraphs': '2.2.0'}
    expression = ';'.join('stopifnot(as.character(packageVersion("%s")) == "%s")' % item for item in expected.items())
    # R normalizes hyphens in package_version to dots.
    subprocess.run(['Rscript', '--vanilla', '-e', expression], check=True)
