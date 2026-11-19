#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f "$ROOT/ama.caption-confidence.json" ]]; then
  SERVICE_CONFIG="$ROOT/ama.caption-confidence.json"
  "$ROOT/.venv/bin/python" "$ROOT/scripts/connect_confidence_pool.py" start --config "$ROOT/local_data/aistudio/current_caption_confidence_hosts.json"
  DEFAULT_IMAGE_SERVICE="http://127.0.0.1:18220"
else
  SERVICE_CONFIG="$ROOT/ama.confidence.json"
  DEFAULT_IMAGE_SERVICE="http://127.0.0.1:18200"
  bash "$ROOT/scripts/connect_confidence_service.sh"
fi
if [[ "$SERVICE_CONFIG" == "$ROOT/ama.confidence.json" && -f "$ROOT/local_data/aistudio/current_context_confidence_hosts.json" ]]; then
  "$ROOT/.venv/bin/python" "$ROOT/scripts/connect_confidence_pool.py" start --config "$ROOT/local_data/aistudio/current_context_confidence_hosts.json"
fi
export AISTUDIO_API_KEY="${AISTUDIO_API_KEY:-local}"
export AMA_IMAGE_SERVICE_URL="${AMA_IMAGE_SERVICE_URL:-$DEFAULT_IMAGE_SERVICE}"
export AMA_VISION_CONFIG="$SERVICE_CONFIG"
if [[ -n "${AISTUDIO_TOOL_PROXY+x}" ]]; then
  TOOL_PROXY="$AISTUDIO_TOOL_PROXY"
else
  TOOL_PROXY="$("$ROOT/.venv/bin/python" - <<'PY'
import socket
try:
    with socket.create_connection(('127.0.0.1',13678),timeout=.5):pass
    print('http://127.0.0.1:13678')
except OSError:
    print('direct')
PY
)"
fi
if [[ "$TOOL_PROXY" == direct ]]; then
  # Explicit empties also keep dotenv from reviving a stale proxy for this process.
  export HTTPS_PROXY='' HTTP_PROXY='' ALL_PROXY='' https_proxy='' http_proxy='' all_proxy=''
else
  export HTTPS_PROXY="$TOOL_PROXY" HTTP_PROXY="$TOOL_PROXY"
  export https_proxy="$TOOL_PROXY" http_proxy="$TOOL_PROXY"
fi
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec "$ROOT/.venv/bin/python" -m ama.web --config "$SERVICE_CONFIG" "$@"
