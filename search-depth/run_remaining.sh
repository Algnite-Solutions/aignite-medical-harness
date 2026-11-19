#!/bin/bash
# ============================================================================
# 续跑剩余曲线（幂等：已跑完的题自动跳过，可反复执行）
# ----------------------------------------------------------------------------
# 任务：lookahead 前瞻搜索，前 40 题，n=8 / eval-k=8，delta(无标签) 与 sim(有标签)
#
# 已完成（无需再跑）：
#   delta d=2  →  runs/lookahead_delta_d2_20261020T115303.jsonl (28)
#              +  runs/lookahead_delta_d2_20261020T124240.jsonl (12)
#   sim   d=2  →  runs/lookahead_sim_d2_20261020T131057.jsonl (40)
#   delta d=3  →  runs/lookahead_delta_d3_20261020T141833.jsonl (40)
#
# 本脚本负责剩余三条：sim d=3、delta d=4、sim d=4
# 如果某条已经部分完成，只补缺的题（数据会写到新的 jsonl，分析时按曲线把文件合起来即可）。
#
# 用法：  ./run_remaining.sh
# ============================================================================
cd "$(dirname "$0")" || exit 1

# 防重复启动：已有 lookahead 在跑就退出
if pgrep -f "lookahead_select.py" > /dev/null; then
  echo "[!] 已有 lookahead_select.py 在运行，先等它结束或先 kill，再执行本脚本"
  exit 1
fi

set -a; source ../.env; set +a
export AMA_CONFIG_PATH=/root/ama_local.json     # 本地 ama.json，避免每次调用读 NFS
export AMA_VISION_CONFIG=/root/ama_local.json
DS=/root/ama_data/medthinkvqa_test              # 本地数据集副本
COMMON="--models qwen35-t10 qwen35-t10-b --workers 8 --n 8 --eval-k 8 --m 8 --min-votes 4"

# 每条曲线「已有的数据文件」（补跑后新生成的文件请手动追加到对应变量）
# 2026-10-20 晚：三条曲线已全部跑完 40 题，下方登记的是全量文件
SIM3_FILES="lookahead_sim_d3_20261020T153448.jsonl lookahead_sim_d3_20261020T203706.jsonl"
DELTA4_FILES="lookahead_delta_d4_20261020T205741.jsonl"
SIM4_FILES="lookahead_sim_d4_20261020T221318.jsonl"

missing () {   # $1=signal $2=depth $3=已有文件名(空格分隔) → 打印缺的 case id
  python3 - "$1" "$2" "$3" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "../src")
from ama.data import load_dataset
sig, depth, srcs = sys.argv[1], sys.argv[2], sys.argv[3].split()
f40 = [ep.id for ep in load_dataset(Path("../datasets/medthinkvqa_test"),
                                    with_targets=True).episodes[:40]]
done = set()
for s in srcs:
    p = Path("runs") / s
    if p.exists():
        for line in p.open(encoding="utf-8"):
            if line.strip():
                done.add(json.loads(line)["case"])
print(" ".join(c for c in f40 if c not in done))
PY
}

run_curve () {  # $1=signal $2=depth $3=已有文件
  local sig=$1 d=$2 srcs=$3
  local miss n
  miss=$(missing "$sig" "$d" "$srcs")
  n=$(echo $miss | wc -w)
  if [ "$n" -eq 0 ]; then
    echo "=== [skip] $sig depth=$d 已有 40 题 ==="
    return
  fi
  date; echo "=== lookahead $sig depth=$d （补 $n 题）==="
  python3 lookahead_select.py --dataset "$DS" $COMMON --signal "$sig" --depth "$d" --cases $miss \
    > "runs/lookahead2_${sig}_d${d}_remaining.log" 2>&1
  echo "    完成，日志 runs/lookahead2_${sig}_d${d}_remaining.log"
}

run_curve sim   3 "$SIM3_FILES"
run_curve delta 4 "$DELTA4_FILES"
run_curve sim   4 "$SIM4_FILES"
date; echo "=== 全部完成 ==="