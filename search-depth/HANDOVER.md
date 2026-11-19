# search-depth 交接说明

> 更新：2026-10-20 24:00（**全部 9 条曲线已跑完，实验收官**）
>
> 注意：10-20 16:11 左右机器被重置过一次（模型/向量服务、本地数据副本全丢）。
> 当晚已重建：sglang 0.5.10.post1 + Qwen3.5-9B（/root/models）、
> /root/ama_data/medthinkvqa_test、/root/ama_local.json，三条剩余曲线当晚补齐。
> 汇总随时可用 `python3 summarize.py`（加 `--per-case` 出逐题矩阵）重现。

## 1. 这个任务在做什么

在医学影像诊断数据集 **MedThinkVQA test** 上，比较不同**搜索策略**下模型的开放诊断能力。

所有方法共享同一套契约（保证可比）：
- 同一份 system prompt（`config.py` 的 `SYSTEM_DIAGNOSIS`）：隐藏题目选项，让模型自己下诊断，输出 `Final diagnosis: <病名>`
- 图像**不进 prompt**，必须调 `analyze_images` 工具（tool_only）
- 同一套工具（`src/ama/medical_tools.py`）
- 打分：token F1 + 句向量语义相似度（对 `targets.jsonl` 的 `correct_answer_text`）

两类"选择信号"：
- **delta（无标签）**：每一步选「|Δ置信度| 最大」的方向。置信度 = N 条动作文本嵌入的两两余弦均值。
- **sim（有标签）**：每一步选「与标准答案嵌入相似度最高」的方向。**含测试集泄漏**，只能当有标签对照/上限，不能当方法性能。

三套实现：
| 脚本 | 方法 |
|---|---|
| `plain_diagnosis.py` | 普通 agent 基线（无搜索，单条轨迹） |
| `consistency_select.py` | 贪心搜索（1 步），delta 信号；`--min-votes` 控制停止阈值 |
| `oracle_select.py` | 贪心搜索（1 步），sim 信号；= 有标签对照 |
| **`lookahead_select.py`** | **d 步前瞻（非贪心）搜索**，`--signal delta\|sim`，`--depth d` |

**`lookahead_select.py` 一轮的流程**（当前版本）：
```
1. 当前状态采 N=8 个候选动作
2. 对每个候选 i：执行 → S_i；
   从 S_i 生成 N 条 rollout，每条是一条【直链】走 d-1 步（每步只采 1 次、执行、继续；
   某步不再调工具即提前结束=作答）。不分叉、不看中间状态。
3. 每条 rollout 的【末端】再采 K(=eval-k) 次算指标：
      delta: |末端置信度 − 起点置信度|      sim: 末端与 gold 的相似度
   本轮 64 条链里选【末端指标最好】的那条，沿它一次前进 d 步。
4. 终止（老规矩）：本轮所有 rollout 里 ≥4 条作答且严格过半一致 → 取多数票结束。
```

## 2. 运行环境

| 项 | 值 |
|---|---|
| 模型服务 | `localhost:8000` 和 `localhost:8001`（两个 Qwen3.5-9B 副本，sglang，tp=2）——脚本在其间**轮转** |
| 向量服务 | `localhost:8100`（all-MiniLM-L6-v2） |
| 模型别名 | `ama.json` 里的 `qwen35-t10`(→8000) / `qwen35-t10-b`(→8001) |
| 数据集（repo） | `../datasets/medthinkvqa_test`（720 例，前 40 例用于本实验） |
| **数据集（本地副本）** | **`/root/ama_data/medthinkvqa_test`**（598 MB，推荐用这个） |
| **配置文件（本地副本）** | **`/root/ama_local.json`**（`ama.json` 的拷贝） |

**为什么要本地副本**：仓库在 `/ossfs`（**NFS**，94% 满）。`Model.from_config` 原来**每次模型调用都重读 `ama.json`**，高并发（workers=8、数百线程）时会把 NFS 打满 → 线程卡在 `D` 态 → **整批停滞**。所以：
- 数据集和 `ama.json` 都放本地盘；
- `config.py` 的 `CONFIG_PATH` 已支持环境变量覆盖：`AMA_CONFIG_PATH`。

如服务重启过，用这个探活：
```bash
curl -s -m5 localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -H 'Authorization: Bearer dummy' \
  -d '{"model":"Qwen3.5-9B","messages":[{"role":"user","content":"hi"}],"max_tokens":4}'
curl -s -m5 localhost:8100/v1/models
```

## 3. 脚本清单

| 文件 | 作用 |
|---|---|
| `config.py` | 所有默认值（模型/温度/工具/数据集/采样档位/提示词）+ 路径环境变量开关 |
| `endpoints.py` | 多端点轮转：主模型与视觉模型在 8000/8001 间分摊 |
| `lookahead_select.py` | **前瞻搜索（当前主力）** |
| `consistency_select.py` | 贪心 delta 基线（`--min-votes 4` 与前瞻同口径） |
| `oracle_select.py` | 贪心 sim 基线（有标签对照） |
| `oracle_select_v1.py` | 更早的 oracle 版本（τ=0.9 命中停止），历史对照 |
| `consistency_select_v1.py` | 更早的 consistency 版本 |
| `plain_diagnosis.py` | 无搜索基线 |
| **`run_remaining.sh`** | **续跑脚本（幂等，推荐用它重启）** |
| `run_local.sh` | 本地盘跑剩余 5 条曲线的调度脚本（作业已在进行，可作参考） |
| `run_lookahead2.sh` / `run_resume.sh` | 之前的调度脚本（含 NFS 路径，已被 run_local.sh 取代） |
| `run_vok_pipeline.sh` | 更早的补跑流水线（10-18） |

## 4. 结果文件对应关系（前 40 题口径）

数据都是 JSONL，**一行一个 case**，实时落盘（每写完一行 flush，中断不丢已完成的题）。

| 方法 | 数据文件 | n |
|---|---|---|
| plain（无搜索） | `plain_diagnosis_20261019T195512.jsonl`（100 题全集，取前 40） | 40 |
| delta d=1（贪心 consistency ≥4） | `consistency_20261019T212155.jsonl` + `consistency_20261020T085508.jsonl` | 40 |
| delta d=2（lookahead） | `lookahead_delta_d2_20261020T115303.jsonl` + `lookahead_delta_d2_20261020T124240.jsonl` | 40 |
| delta d=3（lookahead） | `lookahead_delta_d3_20261020T141833.jsonl` | 40 |
| delta d=4（lookahead） | `lookahead_delta_d4_20261020T205741.jsonl` | 40 |
| sim d=1（贪心 oracle） | `oracle_mv_20261019T214209.jsonl` + `oracle_mv_20261020T092004.jsonl` | 40 |
| sim d=2（lookahead） | `lookahead_sim_d2_20261020T131057.jsonl` | 40 |
| sim d=3（lookahead） | `lookahead_sim_d3_20261020T153448.jsonl` + `lookahead_sim_d3_20261020T203706.jsonl` | 40 |
| sim d=4（lookahead） | `lookahead_sim_d4_20261020T221318.jsonl` | 40 |
| sim d=1（旧 oracle_v1，τ=0.9 停） | `oracle_20261018T112447.jsonl` | 20 |

> 一条曲线的数据可能分在多个文件里（重启/补跑会产生新文件），**分析时按曲线把文件合并去重即可**。

## 5. 最终结果（前 40 题，全部完成）

| 方法 | n | F1 | sim |
|---|---|---|---|
| plain（无搜索） | 40 | 0.1279 | 0.3772 |
| delta d=1（贪心） | 40 | 0.0549 | 0.3594 |
| delta d=2（前瞻） | 40 | 0.0991 | 0.3680 |
| delta d=3（前瞻） | 40 | 0.1114 | **0.3744** ← 峰值 |
| delta d=4（前瞻） | 40 | 0.0839 | 0.3051 ← 反转 |
| sim d=1（贪心） | 40 | 0.2746 | 0.5838 |
| sim d=2（前瞻） | 40 | 0.3574 | 0.6264 |
| sim d=3（前瞻） | 40 | 0.3709 | 0.6300 |
| sim d=4（前瞻） | 40 | 0.3634 | 0.6363 |
| sim d=1（旧 oracle_v1，τ 停） | 20 | 0.3878 | 0.6523 |

**最终结论**：
1. **有标签 ≫ 无标签**（sim 最好 0.636 vs delta 最好 0.374）：瓶颈是**信号质量**，不是搜索深度。
2. **前瞻优于贪心**，但收益集中在 1→2 步：sim +0.043（d1→d2），d2→d3 只 +0.004，d=4 基本持平（+0.006，F1 还略降）——**sim 侧 d=2 后饱和**。
3. **delta 侧深度收益是倒 U 型**：0.359→0.368→0.374→**0.305**。d=3 是峰（仍未追平 plain 0.3772），d=4 显著反转、低于 d=1——无标签置信度信号深搜时被噪声主导。
4. 停止方式健康：前瞻各曲线 40/40 均多数票停止，无撞 max_steps。

## 6. 如何重启

### 6.1 正常续跑（推荐）
```bash
cd /ossfs/workspace/aignite-medical-harness/search-depth
./run_remaining.sh
```
`run_remaining.sh` 是**幂等**的：它会先检查每条曲线已跑出多少题，只补缺的；已完成的曲线直接 skip。它还会在检测到已有 `lookahead_select.py` 在跑时拒绝启动（防重复）。

**注意**：脚本里 `SIM3_FILES / DELTA4_FILES / SIM4_FILES` 三个变量登记的是"该曲线已有的数据文件"。
**如果某条曲线是重头跑的（生成了新的 jsonl），把新文件名追加进去**，否则下次续跑会以为没跑过而全部重来。

### 6.2 从零跑某一条曲线（比如 delta d=4）
```bash
cd /ossfs/workspace/aignite-medical-harness/search-depth
source ../.env
export AMA_CONFIG_PATH=/root/ama_local.json
export AMA_VISION_CONFIG=/root/ama_local.json
nohup python3 lookahead_select.py \
  --dataset /root/ama_data/medthinkvqa_test \
  --models qwen35-t10 qwen35-t10-b \
  --signal delta --depth 4 --limit 40 \
  --workers 8 --n 8 --eval-k 8 --m 8 --min-votes 4 \
  > runs/lookahead2_delta_d4_local.log 2>&1 &
```
把 `--signal` / `--depth` 换成需要的即可（`delta|sim` × `2|3|4`）。

### 6.3 只剩个别题要补
```bash
python3 lookahead_select.py --dataset /root/ama_data/medthinkvqa_test \
  --models qwen35-t10 qwen35-t10-b --signal sim --depth 3 \
  --cases mtvqa-10304 mtvqa-10525 … \
  --workers 8 --n 8 --eval-k 8 --m 8 --min-votes 4
```
（`--cases` 覆盖 `--limit`）

### 6.4 看进度
```bash
cd .../search-depth
for f in runs/lookahead2_*_local.log; do echo "$f: $(grep -c '^\[' $f)/40"; done   # 各条完成题数
grep -hE '^signal=' runs/lookahead2_*.log         # 已完成曲线的汇总（F1/sim）
nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader   # GPU 应在 80%+
```

## 7. 已知坑 / 注意事项

1. **必须 export `AMA_CONFIG_PATH` / `AMA_VISION_CONFIG` 指向本地 `ama.json`**，否则又会走 NFS 热路径（见第 2 节）。
2. **`--workers` 不要超过 8**。workers=8 时每个 case 内部已有约 64 线程；再往上会在高并发下整体停滞。
3. **`--depth 1` 不能用**。当前实现里 depth=1 时 N 条 rollout 全停在同一个状态，然后取 N 次独立评估的**最大值**，会系统性抬高分数。**delta d=1 / sim d=1 请用贪心脚本**（`consistency_select.py` / `oracle_select.py`）。
4. **数据实时落盘**：`lookahead_select.py` 每完成一题就 `write + flush`，中断不会丢已完成的题；但**正在跑的那题会丢**（无断点续跑，靠 `--cases` 手工补）。
5. **旧的 lookahead 结果已全部作废并删除**：早期实现是「中间状态分叉 + 逐个评估」，与现在的「直链 rollout + 末端评估」不同，两者结果不可比。
6. **`runs/archive/`** 存的是早期重复实验与部分跑的产物，只作保底，正式分析不要用。

## 8. 目录现状

```
search-depth/
├── HANDOVER.md              ← 本文档
├── config.py / endpoints.py
├── lookahead_select.py      ← 前瞻搜索（主力）
├── consistency_select.py / oracle_select.py / plain_diagnosis.py   ← 三个基线
├── run_remaining.sh         ← 【重启入口】幂等续跑
├── run_local.sh / run_lookahead2.sh / run_resume.sh  ← 历史调度脚本
├── cases_21_40.txt / cases_missing.txt               ← 辅助用例清单
└── runs/                    ← 22 个文件：有效结果 + 日志
    └── archive/             ← 44 个文件：早期/部分产物（保底）
```