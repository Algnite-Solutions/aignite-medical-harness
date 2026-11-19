#!/usr/bin/env bash
# Local AMA testing UI, with the existing AI Studio forwards and tool proxy.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ "${AMA_USE_LEGACY_UI:-0}" != 1 && -f "$ROOT/ama.confidence.json" ]]; then
  exec bash "$ROOT/scripts/run_confidence_ui.sh" "$@"
fi
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  echo 'Create .venv and install: python -m pip install -e ".[dev,web]"' >&2
  exit 1
fi
if ! "$PYTHON" -c 'from PIL import Image' >/dev/null 2>&1; then
  echo 'Install UI image support: .venv/bin/python -m pip install -e ".[web]"' >&2
  exit 1
fi
if ! bash "$ROOT/scripts/connect_aistudio.sh" "${AISTUDIO_SSH_PORT:-63444}"; then
  echo 'H20 forwards unavailable; the shared pool will use remaining healthy replicas.' >&2
fi
if ! bash "$ROOT/scripts/connect_aistudio_h20b.sh" "${AISTUDIO_H20B_SSH_PORT:-63443}"; then
  echo 'Second H20 forwards unavailable; the shared pool will use remaining healthy replicas.' >&2
fi
if ! bash "$ROOT/scripts/connect_aistudio_l20x4.sh" "${AISTUDIO_L20X4_SSH_PORT:-59477}"; then
  echo 'L20X forwards unavailable; the shared pool will use remaining healthy replicas.' >&2
fi
export AISTUDIO_API_KEY="${AISTUDIO_API_KEY:-local}"
TOOL_PROXY="${AISTUDIO_TOOL_PROXY:-http://127.0.0.1:13678}"
if [[ "$TOOL_PROXY" == direct ]]; then
  unset HTTPS_PROXY HTTP_PROXY ALL_PROXY https_proxy http_proxy all_proxy
else
  export HTTPS_PROXY="$TOOL_PROXY" HTTP_PROXY="$TOOL_PROXY"
  export https_proxy="$TOOL_PROXY" http_proxy="$TOOL_PROXY"
fi
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
if [[ -f "$ROOT/local_data/medagentbench/runtime.json" ]]; then
  "$PYTHON" "$ROOT/scripts/medagentbench_fhir.py" start || echo 'FHIR startup failed; the MedAgentBench page will show its actual readiness.' >&2
fi
exec "$PYTHON" -m ama.web "$@"
