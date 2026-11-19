#!/bin/bash
# 用【新版】lookahead 实现重跑（旧实现的 6 条曲线已作废）：
#   n=8（外层搜索预算），eval-k=8（末端采样），depth=2/3/4，delta 与 sim，前 40 题。
# 顺序：先 depth=2（两个信号），再 3、4。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
MM="--models qwen35-t10 qwen35-t10-b"
for d in 2 3 4; do
  for sig in delta sim; do
    date; echo "=== lookahead ${sig} depth=${d} n=8 (cases 1-40) ==="
    python3 lookahead_select.py --dataset "$DS" --signal "$sig" --depth "$d" \
      --models qwen35-t10 qwen35-t10-b --limit 40 --workers 8 \
      --n 8 --eval-k 8 --m 8 --min-votes 4 \
      > "runs/lookahead2_${sig}_d${d}.log" 2>&1
  done
done
date; echo "=== 全部完成 ==="