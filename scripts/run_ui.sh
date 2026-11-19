#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export AISTUDIO_API_KEY="${AISTUDIO_API_KEY:-local}"
export NO_PROXY="127.0.0.1,localhost,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
exec "${AMA_PYTHON:-$ROOT/.venv/bin/python}" -m ama.web "$@"
