#!/bin/bash
# 续跑：delta d=2 已完成 28/40，先补 12 题；再跑其余曲线。
# workers 从 8 降到 4（高并发下客户端曾整体停滞）。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
M="--models qwen35-t10 qwen35-t10-b"
COMMON="$M --workers 4 --n 8 --eval-k 8 --m 8 --min-votes 4"

run_one() {  # $1=signal $2=depth  [$3=cases 覆盖]
  date; echo "=== lookahead $1 depth=$2 ${3:+cases} ==="
  if [ -n "$3" ]; then
    python3 lookahead_select.py --dataset "$DS" $COMMON --signal "$1" --depth "$2" --cases $3 \
      > "runs/lookahead2_$1_d$2$4.log" 2>&1
  else
    python3 lookahead_select.py --dataset "$DS" $COMMON --signal "$1" --depth "$2" --limit 40 \
      > "runs/lookahead2_$1_d$2.log" 2>&1
  fi
}

# 1) 补 delta d=2 缺的 12 题
run_one delta 2 "$(cat cases_missing.txt)" _resume
# 2) 其余曲线
run_one sim   2
run_one delta 3
run_one sim   3
run_one delta 4
run_one sim   4
date; echo "=== 全部完成 ==="