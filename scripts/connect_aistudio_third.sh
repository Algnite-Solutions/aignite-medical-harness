#!/usr/bin/env bash
# Auxiliary A800 instance. Keep the original H20 ports/tunnel untouched.
set -euo pipefail
PORT="${1:-56709}"
ACTION="${2:-start}"
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT > 0 && PORT < 65536 )) || exit 2
CONTROL="/tmp/ama-third-${UID}-${PORT}.sock"
case "$ACTION" in
  stop) ssh -S "$CONTROL" -O exit -p "$PORT" 127.0.0.1; exit ;;
  start|status) ;;
  *) echo 'Usage: connect_aistudio_a800.sh [SSH_PORT] [start|status|stop]' >&2; exit 2 ;;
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
    -L 127.0.0.1:38003:127.0.0.1:8003 127.0.0.1
fi
python3 - <<'PY'
import json,urllib.request
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for port in range(38000,38004):
    base=f'http://127.0.0.1:{port}/v1'
    with opener.open(base+'/models',timeout=15) as response:
        names={row['id'] for row in json.load(response)['data']}
    if 'Qwen3.5-9B' not in names:raise SystemExit('Unexpected model at '+base)
    print(base+' -> Qwen3.5-9B (A800)')
PY
