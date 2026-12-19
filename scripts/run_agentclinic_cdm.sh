#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN=${PYTHON_BIN:-python3}
TOOLS="${ROOT}/src/ama/importers/agentclinic_cdm_tools.py"

case "${1:-help}" in
  import)
    shift
    extra=()
    if [[ -n "${IMAGES_DIR:-}" ]]; then
      extra+=(--images-dir "$IMAGES_DIR")
    fi
    "$PYTHON_BIN" -m ama.importers.agentclinic_cdm \
      --variant "${VARIANT:?Set VARIANT (medqa|nejm|spec|mimiciv|lang)}" \
      --source "${RAW:?Set RAW source JSONL or directory}" \
      --out "${OUT:?Set OUT new dataset directory}" \
      "${extra[@]}" "$@"
    ;;
  run)
    shift
    "$PYTHON_BIN" -m ama.cli run "${DATASET:?Set DATASET path (e.g. /mnt/nas/data/processed/ama_benchmark/agentclinic/medqa/open_qa)}" \
      --model "${MODEL:?Set MODEL alias}" \
      --split "${SPLIT:-diagnosis}" \
      --tools "$TOOLS" \
      --concurrency "${CONCURRENCY:-4}" \
      --max-calls "${MAX_CALLS:-24}" \
      --timeout "${TIMEOUT:-600}" \
      "$@"
    ;;
  eval)
    shift
    "$PYTHON_BIN" -m ama.cli eval "${RUN:?Set RUN directory}" \
      --dimension "${DIMENSION:-answer}" \
      "$@"
    ;;
  *)
    printf '%s\n' \
      'Usage: bash scripts/run_agentclinic_cdm.sh {import|run|eval} [extra args]' \
      '  import: VARIANT=medqa RAW=/path/to/raw OUT=/path/to/open_qa [IMAGES_DIR=/path/to/images] bash scripts/run_agentclinic_cdm.sh import' \
      '  run:    DATASET=/mnt/nas/data/processed/ama_benchmark/agentclinic/medqa/open_qa MODEL=dgx-qwen36 [SPLIT=diagnosis] bash scripts/run_agentclinic_cdm.sh run' \
      '  eval:   RUN=/path/to/run_dir bash scripts/run_agentclinic_cdm.sh eval'
    ;;
esac
