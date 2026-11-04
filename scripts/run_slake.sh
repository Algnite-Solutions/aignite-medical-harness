#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN=${PYTHON_BIN:-python3}
case "${1:-help}" in
  import)
    shift
    "$PYTHON_BIN" -m ama.cli import slake --source "${RAW:?Set RAW}" --out "${OUT:?Set OUT}" "$@"
    ;;
  prepare|verify|smoke|run|eval|compare)
    command=$1
    shift
    "$PYTHON_BIN" -m scripts.slake "$command" --dataset "${DATASET:?Set DATASET}" "$@"
    ;;
  *)
    printf '%s\n' 'Usage: DATASET=/path/to/slake-task bash scripts/run_slake.sh {prepare|verify|smoke|run|eval|compare} [options]' \
      'Import: RAW=/path/to/raw OUT=/path/to/new/slake-task bash scripts/run_slake.sh import' \
      'prepare/eval/compare require --evaluation-lock /controlled/path/evaluation.lock.json.' \
      'run/smoke require one --alias; eval/compare accept repeated --alias.' \
      'Set --root for controlled run storage; run --acknowledge-interrupted only after inspecting the record.'
    ;;
esac
