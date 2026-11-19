#!/bin/bash
# 剩余曲线：数据与 ama.json 都走【本地盘】，避开 NFS 热路径（并发回到 8）。
# delta d=2 已在 NFS 上跑满 40 题（28 + 补 12），此处不重跑。
cd "$(dirname "$0")"
set -a; source ../.env; set +a
export AMA_CONFIG_PATH=/root/ama_local.json          # 模型别名（热路径）
export AMA_VISION_CONFIG=/root/ama_local.json        # 视觉专家用的别名
DS=/root/ama_data/medthinkvqa_test
COMMON="--models qwen35-t10 qwen35-t10-b --workers 8 --n 8 --eval-k 8 --m 8 --min-votes 4"

run_one() {
  date; echo "=== lookahead $1 depth=$2 (local) ==="
  python3 lookahead_select.py --dataset "$DS" $COMMON --signal "$1" --depth "$2" --limit 40 \
    > "runs/lookahead2_$1_d$2_local.log" 2>&1
}

run_one sim   2
run_one delta 3
run_one sim   3
run_one delta 4
run_one sim   4
date; echo "=== 全部完成 ==="