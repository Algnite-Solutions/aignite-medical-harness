#!/bin/bash
# 第二批：第 21-40 个 case，6 条曲线各再跑 20 题（累计 40 题）。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
MM="--models qwen35-t10 qwen35-t10-b"
CASES=$(cat cases_21_40.txt)
for sig in delta sim; do
  for d in 2 3 4; do
    date; echo "=== signal=$sig depth=$d (cases 21-40) ==="
    python3 lookahead_select.py --dataset $DS $MM --signal $sig --depth $d \
      --cases $CASES --workers 2 --n 8 --m 8 --min-votes 4 \
      > runs/lookahead_${sig}_d${d}_p2.log 2>&1
  done
done
date; echo "=== 全部完成 ==="
