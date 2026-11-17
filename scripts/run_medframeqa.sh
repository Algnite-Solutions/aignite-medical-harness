#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$repo_root/src:$repo_root${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python3}
case "${1:---help}" in
  import)
    shift
    "$PYTHON_BIN" -m ama.cli import medframeqa "$@"
    ;;
  *)
    "$PYTHON_BIN" -m scripts.medframeqa "$@"
    ;;
esac
