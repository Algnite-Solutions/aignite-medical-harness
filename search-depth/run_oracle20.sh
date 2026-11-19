#!/bin/bash
# oracle 20（对 ref 的 sim 选择 + min_votes=4 多数票终止），双端点。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
date; echo "=== oracle 20 (sim选择 + min_votes=4) ==="
python3 oracle_select.py --dataset ../datasets/medthinkvqa_test \
  --models qwen35-t10 qwen35-t10-b --limit 20 --workers 4 \
  > runs/oracle20_mv_dual.log 2>&1
date; echo "=== 完成 ==="
