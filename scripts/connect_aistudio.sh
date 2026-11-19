#!/usr/bin/env bash
# Forward the AI Studio inference endpoints to this Mac. No remote commands run.
set -euo pipefail

SSH_PORT="${1:-${AISTUDIO_SSH_PORT:-63444}}"
ACTION="${2:-start}"
if ! [[ "$SSH_PORT" =~ ^[0-9]+$ ]] || (( SSH_PORT < 1 || SSH_PORT > 65535 )); then
  echo 'SSH port must be between 1 and 65535.' >&2
  exit 2
fi
case "$ACTION" in start|stop|status) ;; *) echo 'Usage: connect_aistudio.sh [SSH_PORT] [start|stop|status]' >&2; exit 2 ;; esac

CONTROL="/tmp/ama-aistudio-${UID}-${SSH_PORT}.sock"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON_BIN:-$ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON=python3; fi

if [[ "$ACTION" == stop ]]; then
  ssh -S "$CONTROL" -O exit -p "$SSH_PORT" 127.0.0.1
  exit
fi
if ! ssh -S "$CONTROL" -O check -p "$SSH_PORT" 127.0.0.1 >/dev/null 2>&1; then
  if [[ "$ACTION" == status ]]; then
    echo "AI Studio tunnel is not running for SSH port $SSH_PORT." >&2
    exit 1
  fi
  ssh -fN -M -S "$CONTROL" -p "$SSH_PORT" \
    -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:8000:127.0.0.1:8000 \
    -L 127.0.0.1:8001:127.0.0.1:8001 \
    -L 127.0.0.1:8002:127.0.0.1:8002 \
    -L 127.0.0.1:8003:127.0.0.1:8003 \
    -L 127.0.0.1:8100:127.0.0.1:8100 127.0.0.1
fi

"$PYTHON" - "$CONTROL" "$SSH_PORT" <<'PY'
import json
import socket
import subprocess
import sys
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
expected = {port: 'Qwen3.8-27B' for port in range(8000, 8004)}
expected[8100] = 'all-MiniLM-L6-v2'
for port, name in expected.items():
    # An existing multiplexed connection may predate the four-replica deployment.
    try:
        with socket.create_connection(('127.0.0.1', port), timeout=1):
            pass
    except OSError:
        subprocess.run(['ssh', '-S', sys.argv[1], '-O', 'forward', '-p', sys.argv[2],
                        '-L', f'127.0.0.1:{port}:127.0.0.1:{port}', '127.0.0.1'], check=True)
    base = f'http://127.0.0.1:{port}/v1'
    with opener.open(base + '/models', timeout=15) as response:
        models = json.load(response)['data']
    if name not in {model['id'] for model in models}:
        raise SystemExit(f'{base}: expected {name}, got {models}')
    print(f'{base} -> {name}')
PY
