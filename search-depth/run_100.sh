#!/bin/bash
# 前 100 题三个方法串行跑（双端点 8000/8001 轮转）：
#   1) plain_diagnosis  —— 普通 agent 基线
#   2) consistency_select —— 无标签（一致性 |Δ| 选择 + ≥2 多数票终止）
#   3) oracle_select    —— 有标签（对 ref 的 sim 最大者前进 + ≥4 多数票终止）
cd "$(dirname "$0")"
set -a; source ../.env; set +a
DS=../datasets/medthinkvqa_test
M="--models qwen35-t10 qwen35-t10-b"

date; echo "=== [1/3] plain 100 ==="
python3 plain_diagnosis.py --dataset $DS $M --limit 100 --workers 8 > runs/plain100_dual.log 2>&1
date; echo "=== [2/3] consistency 100 ==="
python3 consistency_select.py --dataset $DS $M --limit 100 --workers 2 > runs/consistency100_dual.log 2>&1
date; echo "=== [3/3] oracle 100 ==="
python3 oracle_select.py --dataset $DS $M --limit 100 --workers 4 > runs/oracle100_dual.log 2>&1
date; echo "=== 全部完成 ==="
