#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)/src:$(cd "$(dirname "$0")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python3}
case "${1:-help}" in
  import)
    shift
    "$PYTHON_BIN" -m ama.cli import vqa-rad --source "${RAW:?Set RAW}" --out "${OUT:?Set OUT}" "$@"
    ;;
  verify)
    shift
    "$PYTHON_BIN" -m scripts.verify_vqa_rad --source "${RAW:?Set RAW}" --dataset "${DATASET:?Set DATASET}" "$@"
    ;;
  prepare|run|compare|export)
    command=$1
    shift
    "$PYTHON_BIN" -m scripts.vqa_rad_benchmark "$command" "$@"
    ;;
  *)
    printf '%s\n' \
      'Usage: bash scripts/run_vqa_rad.sh {import|verify|prepare|run|compare|export} [options]' \
      'import/verify: RAW=/pinned/snapshot OUT=/new/full DATASET=/prepared/full' \
      'prepare --dataset /prepared/full --benchmark /new/cohort --count 200 --seed 42' \
      'run --benchmark /cohort --runs-root /runs --config /models.json --model sol --model sol-flex --workers 2' \
      'compare --benchmark /cohort --runs-root /runs --model sol --model sol-flex' \
      'export --cohort /cohort --out /new/subset/dataset' \
      'Append --help to any command for its options.'
    ;;
esac
