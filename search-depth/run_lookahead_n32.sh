#!/bin/bash
# 搜索预算 N=32（外层），内层保持 8；depth=2；前 40 题；并行开大。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
MM="--models qwen35-t10 qwen35-t10-b"
for sig in delta sim; do
  date; echo "=== lookahead $sig d=2 n=32 (n_inner=8) cases 1-40 ==="
  python3 lookahead_select.py --dataset $DS $MM --signal $sig --depth 2 \
    --limit 40 --workers 4 --n 32 --n-inner 8 --m 8 --min-votes 4 \
    > runs/lookahead_${sig}_d2_n32.log 2>&1
done
date; echo "=== 全部完成 ==="
