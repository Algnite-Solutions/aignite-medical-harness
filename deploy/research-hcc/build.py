"""Verify the base, fetch locked inputs, build, and save image provenance.

python deploy/research-hcc/build.py --receipt runs/hcc-image.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--base', default='ama-scientific-research:swerex-1.4.0')
parser.add_argument('--tag', default='ama-hcc-scientific:20261109')
parser.add_argument('--receipt', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent
expected = json.loads((root / 'debian.lock.json').read_text())['base_image_id']
def inspect(tag):
    return json.loads(subprocess.check_output(['docker', 'image', 'inspect', tag], text=True))[0]
base = inspect(args.base)
if base['Id'] != expected:
    raise SystemExit('base image differs from the locked current AMA science image; rebuild/review the package lock')
subprocess.run([sys.executable, str(root / 'fetch.py')], check=True)
subprocess.run(['docker', 'build', '--pull=false', '--build-arg', 'SCIENCE_BASE=' + args.base, '-t', args.tag, str(root)], check=True)
if inspect(args.base)['Id'] != expected:
    raise SystemExit('base image tag changed during build')
image = inspect(args.tag)
receipt = {'schema': 'ama-hcc-image-v1', 'base_image_id': expected, 'image_id': image['Id'],
           'tag': args.tag, 'architecture': image['Architecture'],
           'build_files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()},
           'libraries': {}}
for filename in ('python-installed.txt', 'debian-installed.txt', 'r-installed.csv'):
    receipt['libraries'][filename] = subprocess.check_output(['docker', 'run', '--rm', '--network', 'none',
        '--read-only', '--cap-drop', 'ALL', '--entrypoint', 'cat', image['Id'], '/opt/ama/hcc/' + filename], text=True)
args.receipt.parent.mkdir(parents=True, exist_ok=True)
args.receipt.write_text(json.dumps(receipt, indent=2) + '\n')
print('Image provenance:', args.receipt)
