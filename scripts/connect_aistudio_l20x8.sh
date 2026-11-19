#!/usr/bin/env bash
# Independent L20X x8 instance: local 38000-38007 -> remote 8000-8007.
set -euo pipefail
PORT="${1:-${AISTUDIO_L20X8_SSH_PORT:-56248}}"
ACTION="${2:-start}"
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT > 0 && PORT < 65536 )) || exit 2
CONTROL="/tmp/ama-l20x8-${UID}-${PORT}.sock"
case "$ACTION" in
  stop) ssh -S "$CONTROL" -O exit -p "$PORT" 127.0.0.1; exit ;;
  start|status) ;;
  *) echo 'Usage: connect_aistudio_l20x8.sh [SSH_PORT] [start|status|stop]' >&2; exit 2 ;;
esac
if ! ssh -S "$CONTROL" -O check -p "$PORT" 127.0.0.1 >/dev/null 2>&1; then
  [[ "$ACTION" == start ]] || exit 1
  ssh -fN -M -S "$CONTROL" -p "$PORT" \
    -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:38000:127.0.0.1:8000 \
    -L 127.0.0.1:38001:127.0.0.1:8001 \
    -L 127.0.0.1:38002:127.0.0.1:8002 \
    -L 127.0.0.1:38003:127.0.0.1:8003 \
    -L 127.0.0.1:38004:127.0.0.1:8004 \
    -L 127.0.0.1:38005:127.0.0.1:8005 \
    -L 127.0.0.1:38006:127.0.0.1:8006 \
    -L 127.0.0.1:38007:127.0.0.1:8007 \
    127.0.0.1
fi
python3 - <<'PY'
import json, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for port in range(38000, 38008):
    base = f'http://127.0.0.1:{port}/v1'
    with opener.open(base + '/models', timeout=15) as response:
        names = {row['id'] for row in json.load(response)['data']}
    if 'Qwen3.5-9B' not in names:
        raise SystemExit('Unexpected model at ' + base)
    print(base + ' -> Qwen3.5-9B (L20X)')
PY
