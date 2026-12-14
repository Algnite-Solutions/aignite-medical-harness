#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
python_bin=${PYTHON_BIN:-python3}

case ${1:-} in
  import|prepare|run)
    : "${AMA_DATA_PATH:?Set AMA_DATA_PATH to the NAS root}"
    cdm="$AMA_DATA_PATH/processed/ama_benchmark/mimic_cdm"
    ;;
  *)
    cat <<'EOF'
Set AMA_DATA_PATH to the restricted NAS root containing raw/ and processed/.
  bash scripts/run_mimic_ext.sh import
  bash scripts/run_mimic_ext.sh prepare REVIEWED_BENCHMARK_SHA256
  RUNS_DIR=/private/runs bash scripts/run_mimic_ext.sh run MODEL [open_qa|classification] [ama run options]
Use --split sample for the 100 cases shared with OpenQA regression or --split all for all 2,400.
Use ama eval RUN --dimension answer on each saved run.
EOF
    case ${1:-} in -h|--help) exit 0;; *) exit 2;; esac
    ;;
esac

case $1 in
  import)
    exec "$python_bin" -m ama.cli import mimic-cdm \
      --source "$AMA_DATA_PATH/raw/mimic-iv-ext-clinical-decision-making" --out "$cdm"
    ;;
  prepare)
    exec "$python_bin" -m ama.cli regression prepare --nas-root "$AMA_DATA_PATH" \
      --benchmark mimic-cdm --suite sample --source "$cdm/open_qa" \
      --source-lock "$cdm/benchmark.json" --source-lock-sha256 "${2:?Provide the reviewed benchmark digest}"
    ;;
  run)
    : "${RUNS_DIR:?Set RUNS_DIR to a restricted output directory}"
    model=${2:?Provide a model from ama.json}
    shift 2
    mode=open_qa
    case ${1:-} in
      classification|open_qa) mode=$1; shift ;;
      ''|--*) ;;
      *) echo 'Expected open_qa or classification' >&2; exit 2 ;;
    esac
    exec "$python_bin" -m ama.cli run "$cdm/$mode" --model "$model" \
      --tools src/ama/importers/mimic_cdm_tools.py --max-calls 24 --timeout 600 \
      --runs-root "$RUNS_DIR/$mode" "$@"
    ;;
esac
