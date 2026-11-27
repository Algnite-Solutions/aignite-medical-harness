#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/src:$root${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PYTHON_BIN:-python3}
case "${1:-help}" in
  import)
    shift
    exec "$python_bin" -m ama.cli import pmc-vqa --source "${RAW:?Set RAW}" --out "${OUT:?Set OUT}" "$@" ;;
  verify)
    shift
    exec "$python_bin" -m scripts.pmc_vqa verify --source "${RAW:?Set RAW}" --dataset "${DATASET:?Set DATASET}" "$@" ;;
  freeze|prepare|demo|run|batch|merge|eval)
    exec "$python_bin" -m scripts.pmc_vqa "$@" ;;
  *)
    echo "Usage: bash scripts/run_pmc_vqa.sh {import|verify|freeze|prepare|demo|run|batch|merge|eval} [options]" ;;
esac
