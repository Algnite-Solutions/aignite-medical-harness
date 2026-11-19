#!/usr/bin/env bash
# Forward the server-local Qwen/confidence gateway. No model or GPU work is started.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -eq 0 && -z "${AMA_CONFIDENCE_SSH_PORT:-}" && -f "$ROOT/local_data/aistudio/current_confidence_hosts.json" ]]; then
  exec "$ROOT/.venv/bin/python" "$ROOT/scripts/connect_confidence_pool.py" start
fi
PORT="${1:-${AMA_CONFIDENCE_SSH_PORT:-62265}}"
ACTION="${2:-start}"
[[ "$PORT" =~ ^[0-9]+$ ]] && (( PORT > 0 && PORT < 65536 )) || exit 2
CONTROL="/tmp/ama-confidence-${UID}-${PORT}.sock"
case "$ACTION" in
  stop) ssh -S "$CONTROL" -O exit -p "$PORT" 127.0.0.1; exit ;;
  start|status) ;;
  *) echo 'Usage: connect_confidence_service.sh [SSH_PORT] [start|status|stop]' >&2; exit 2 ;;
esac
if ! ssh -S "$CONTROL" -O check -p "$PORT" 127.0.0.1 >/dev/null 2>&1; then
  [[ "$ACTION" == start ]] || exit 1
  ssh -fN -M -S "$CONTROL" -p "$PORT" \
    -o BatchMode=yes -o StrictHostKeyChecking=accept-new \
    -o ExitOnForwardFailure=yes -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:18200:127.0.0.1:8200 127.0.0.1
fi
python3 - <<'PY'
import json,urllib.request
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open('http://127.0.0.1:18200/health',timeout=20) as response:
    state=json.load(response)
if state.get('expert_count') != 9 or len(state.get('exposed_tools', [])) != 8 or state.get('status') != 'ready':
    raise SystemExit('Confidence service is not ready: '+json.dumps(state))
print('Server Qwen3.5-9B pool: '+str(sum(r['ready'] for r in state['replicas']))+' healthy replicas; 8 domain expert tools')
PY
