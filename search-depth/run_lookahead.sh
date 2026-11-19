#!/bin/bash
# d 步前瞻（非贪心）搜索：delta/sim × depth 2,3,4，前 20 题，串行。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
MM="--models qwen35-t10 qwen35-t10-b"
for sig in delta sim; do
  for d in 2 3 4; do
    date; echo "=== signal=$sig depth=$d ==="
    python3 lookahead_select.py --dataset $DS $MM --signal $sig --depth $d \
      --limit 20 --workers 2 --n 8 --m 8 --min-votes 4 \
      > runs/lookahead_${sig}_d${d}.log 2>&1
  done
done
date; echo "=== 全部完成 ==="
