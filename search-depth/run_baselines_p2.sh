#!/bin/bash
# 补全 40 题口径：consistency≥4 与 oracle 在 case 21-40 各跑 20 题。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
MM="--models qwen35-t10 qwen35-t10-b"
CASES=$(cat cases_21_40.txt)
date; echo "=== consistency>=4 (cases 21-40) ==="
python3 consistency_select.py --dataset $DS $MM --cases $CASES --workers 2 --n 8 --min-votes 4 \
  > runs/consistency20_m4_p2.log 2>&1
date; echo "=== oracle (cases 21-40) ==="
python3 oracle_select.py --dataset $DS $MM --cases $CASES --workers 4 --n 8 --m 8 --min-votes 4 \
  > runs/oracle20_mv_p2.log 2>&1
date; echo "=== 全部完成 ==="
