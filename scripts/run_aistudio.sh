#!/usr/bin/env bash
# Run AMA against the Qwen3.8-27B Agent backend; model B remains selectable.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
AMA="$ROOT/.venv/bin/ama"
if [[ ! -x "$AMA" ]]; then
  echo 'Install the project in .venv first: .venv/bin/python -m pip install -e ".[dev]"' >&2
  exit 1
fi
case "${1:-}" in
  run|chat)
    bash "$ROOT/scripts/connect_aistudio.sh" "${AISTUDIO_SSH_PORT:-53139}"
    export AISTUDIO_API_KEY="${AISTUDIO_API_KEY:-local}"
    # urllib tools need an HTTP proxy; the user's local proxy also accepts HTTP here.
    TOOL_PROXY="${AISTUDIO_TOOL_PROXY:-http://127.0.0.1:13678}"
    if [[ "$TOOL_PROXY" == direct ]]; then
      unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
    else
      export HTTPS_PROXY="$TOOL_PROXY" HTTP_PROXY="$TOOL_PROXY"
      export https_proxy="$TOOL_PROXY" http_proxy="$TOOL_PROXY"
    fi
    export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
    export no_proxy="$NO_PROXY"
    HAVE_MODEL=0
    HAVE_TIMEOUT=0
    HAVE_TOOLS=0
    for arg in "$@"; do
      case "$arg" in --model|--model=*) HAVE_MODEL=1 ;; --timeout|--timeout=*) HAVE_TIMEOUT=1 ;; --tools|--tools=*) HAVE_TOOLS=1 ;; esac
    done
    if [[ "$HAVE_MODEL" == 0 ]]; then set -- "$@" --model qwen38; fi
    if [[ "$HAVE_TIMEOUT" == 0 ]]; then set -- "$@" --timeout 600; fi
    if [[ "$HAVE_TOOLS" == 0 ]]; then set -- "$@" --tools src/ama/medical_tools.py; fi
    exec "$AMA" "$@"
    ;;
  eval) exec "$AMA" "$@" ;;
  *) echo 'Usage: run_aistudio.sh run DATASET [OPTIONS] | chat DATASET --episode ID [OPTIONS] | eval RUN_DIR' >&2; exit 2 ;;
esac
