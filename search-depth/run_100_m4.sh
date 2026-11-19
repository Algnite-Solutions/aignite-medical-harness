#!/bin/bash
# consistency 同口径重跑：min_votes=4（与 oracle 的终止阈值一致），前 20 题。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
date; echo "=== consistency 20 (min_votes=4) ==="
python3 consistency_select.py --dataset ../datasets/medthinkvqa_test \
  --models qwen35-t10 qwen35-t10-b --limit 20 --workers 2 --min-votes 4 \
  > runs/consistency20_m4_dual.log 2>&1
date; echo "=== 完成 ==="
