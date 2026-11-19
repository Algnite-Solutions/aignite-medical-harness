#!/usr/bin/env bash
# Independent A100 instance: local 18000-18001 -> remote 8000-8001.
set -euo pipefail
PORT="${1:-50148}"
ACTION="${2:-start}"
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT > 0 && PORT < 65536 )) || exit 2
CONTROL="/tmp/ama-a100-${UID}-${PORT}.sock"
case "$ACTION" in
  stop) ssh -S "$CONTROL" -O exit -p "$PORT" 127.0.0.1; exit ;;
  start|status) ;;
  *) echo 'Usage: connect_aistudio_a100.sh [SSH_PORT] [start|status|stop]' >&2; exit 2 ;;
esac
if ! ssh -S "$CONTROL" -O check -p "$PORT" 127.0.0.1 >/dev/null 2>&1; then
  [[ "$ACTION" == start ]] || exit 1
  ssh -fN -M -S "$CONTROL" -p "$PORT" \
    -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:18000:127.0.0.1:8000 \
    -L 127.0.0.1:18001:127.0.0.1:8001 \
    127.0.0.1
fi
python3 - <<'PY'
import json, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for port in range(18000, 18002):
    base = f'http://127.0.0.1:{port}/v1'
    with opener.open(base + '/models', timeout=15) as response:
        names = {row['id'] for row in json.load(response)['data']}
    if 'Qwen3.5-9B' not in names:
        raise SystemExit('Unexpected model at ' + base)
    print(base + ' -> Qwen3.5-9B (A100)')
PY
