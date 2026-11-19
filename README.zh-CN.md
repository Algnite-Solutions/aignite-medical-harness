# AMA — 一个最小化的临床Agent

中文 | [English](README.md)

[![CI](https://github.com/Algnite-Solutions/aignite-medical-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/Algnite-Solutions/aignite-medical-harness/actions/workflows/ci.yml)

Agent 只做三件事：保存历史、请求模型、执行可选工具。它不认识 Episode，也不负责评分。
实验层才决定“什么时候把数据集的下一条 observation 给它”。

![单样本 run 与中文追问 chat 录制](assets/ama-demo.gif)

[视频 MP4](assets/ama-demo.mp4) · [终端记录 .cast](assets/ama-demo.cast)

使用 `glm-vision` 和公开 ROCOv2 样本真实录制：单样本运行、查看保存的结果，再追问
“你把你的预测用中文说一遍”“这个一般是什么病症”，最后演示 `/next` 与 `/quit`。
保留模型原文，包括缺失 caption 和错误的医学推断；演示用于说明操作流程。
GIF/视频缩短了等待时间，录制中的本地路径改为相对路径。
可用 `asciinema play assets/ama-demo.cast` 回放终端记录。

## 安装

```bash
python3 -m pip install -e ".[dev]"
python3 -m pytest -q
# 参照 .env.example，把密钥写入本地 .env。
ama run datasets/rocov2_demo --model qwen36
ama eval runs/<运行目录>
ama chat datasets/rocov2_demo --episode ROCOv2_2023_test_000001 --model qwen36
```

医学影像问答可用 [SLAKE 四题小样本](datasets/slake_demo/DATASET_CARD.zh-CN.md)抽测 `ama chat`。

GitHub Actions 在发往 `main` 的 PR 和 `main` 更新时，使用 Python 3.11 运行确定性测试与 CLI 安装检查。
CI 无需模型 API 密钥。

内网回归的数据准备、双镜像部署、远端工具、DGX Qwen CI 与共享环境提升见
[回归评测指南](docs/regression/README.zh-CN.md)，其中包含当前实测结果及其适用边界。

模型在 `ama.json` 注册；测试假模型只放在 tests，不是运行选项。
注册成功不代表服务一定支持图像或工具，二者混用还需小样本检查。

本次小样本兼容性检查：GLM 返回合法 Decision，但缺少 caption（按空预测评分）；
Qwen 纯文本工具及追问通过，但本次图像输出未满足 Decision 格式，工具返回图像被接口拒绝。
`--model glm-vision` 已跑通运行与评测流程，不代表任务答案完整。这不是模型能力排名。

- `run`：自动依次释放 observation，每个样本用一个新 Agent，每轮返回 JSON Decision。
- `chat`：自动释放第一轮；普通输入是追问，`/next` 才推进一轮，`/quit` 保存退出。
- 最后一轮之后仍可追问；chat 可自然语言回答，是探索记录，**不能评测**。

两者自动检查可见数据，默认使用数据集的 `instructions.txt`。
`--instruction-file 文件` 替换任务说明；`--tools examples/tools.py` 显式启用工具。
默认没有工具，没有摘要或历史裁剪，没有自动重试或 JSON 纠错对话。
`--max-calls 8` 是每条输入的模型调用上限；`--timeout 60` 是单次请求超时秒数。

## 本地 AI Studio 模型

`ama.json` 中的 `qwen35` 使用本地转发的 8000 端口，`qwen35-b` 使用 8001；
两个别名均为服务器上的 `Qwen3.5-9B`，默认开启 thinking。
SSH 入口默认为 `127.0.0.1:57607`，可通过 `AISTUDIO_SSH_PORT` 改变。

```bash
# 已安装 .venv 时：自动建立隧道，默认使用 qwen35。
bash scripts/run_aistudio.sh run datasets/rocov2_demo --split test
bash scripts/run_aistudio.sh chat datasets/rocov2_demo --episode ROCOv2_2023_test_000001
# 选择第二副本：
bash scripts/run_aistudio.sh run datasets/rocov2_demo --split test --model qwen35-b
# 使用实际打印的运行目录评分：
bash scripts/run_aistudio.sh eval runs/<运行目录>
```

启动脚本默认加载 `src/ama/medical_tools.py`，注册单个 `image_expert_with_confidence`。
工具按证据 ID 每次读取一张原图。Qwen3.5-9B 根据像素和受控模态标签描述图片，通用 SII
根据视觉模型的完整 CoT 预测这段描述的参考质量分。终端和本地事件轨迹可查看专家原始 CoT，
主 Agent 的工具消息包含描述、分数和来源，主 Agent 自行选择下一步。
服务启动、转发和冻结版本见 [通用 SII 影像服务](docs/image-confidence-service.zh-CN.md)。

## 本地测试界面

在仓库根目录安装 Web 依赖，再启动界面：

```bash
.venv/bin/python -m pip install -e '.[web]'
bash scripts/run_ui.sh
```

浏览器打开 `http://127.0.0.1:7860`。聊天支持手工上传 PNG/JPG，工具测试 `/tools`
可上传单图或选择 ROCO 示例。病例测试 `/medthink` 读入已有 MedThinkVQA 测试集，
支持简答或选择题。默认给主 Agent 病史、问题和带受控模态的图片 ID，可选直接附图。
图注、标准诊断及参考讨论留在评测层。会话的真实工具调用、返回和最终回答写入 `runs/ui`。

`AMA_MEDTHINK_TEST_PARQUET` 指定原测试 Parquet，`AMA_MEDAGENTBENCH_SOURCE` 指定
MedAgentBench 固定样本与评分器目录。分仓库运行时可指向已有数据。MedAgentBench 的
FHIR 服务及 300 例任务见 [MedAgentBench 界面](docs/medagentbench-ui.zh-CN.md)。

核心实验入口为 `scripts/medthink_expert_pass1.py`（单次工具 Agent）、
`scripts/medthink_expert_controls.py`（直接图像输入及隐藏分数对照）、
`search-depth/run_metrics_v2.py`（多深度搜索）与 `scripts/medagentbench_search.py`（Task 9）。

## 阅读顺序

按“模型请求 → 多轮历史 → 工具循环 → 数据与 CLI”阅读
[最小 Agent 导读](docs/minimal-agent.zh-CN.md)，里面有可直接执行的例子与对应测试。

| 位置 | 唯一职责 |
|---|---|
| `model.py` | 配置别名、发送前编码图像、发一次请求 |
| `agent.py` | 同一个 history 上追加消息，循环至最终回复 |
| `tools.py` | 显式工具定义、Python 函数绑定、返回值 |
| `runner.py` | 释放材料、检查 Decision、run/chat 流程 |
| `cli.py` | 命令入口与独立 eval |
| `data.py` / `scorer.py` | 数据对象与检查 / 评分定义 |
| `recorder.py` | 原始消息、决策和实验配置记录 |

工具文件是可信 Python，不是沙箱。不要让工具读取参考答案或未来轮次。
没有历史协议层、暂停菜单或图像/工具角色改写；服务不支持时明确报错。

## 数据和记录

[SLAKE 英文数据卡](datasets/slake/README.zh-CN.md) 说明固定来源、英文问题导入、OPEN/CLOSED
简单评分和 100 题基线；使用 `bash scripts/run_slake.sh --help` 查看运行与复现入口。

以ROCOv2为例。每张图像是一例、一轮；也只能多轮对话数据。

```bash
ama import rocov2 --source /path/to/ROCOv2 --out datasets/rocov2 --split test --limit 100
ama run datasets/rocov2 --model qwen36 --split test
```

也可用可重复的 `--episode ID` 替代 `--split`，`--runs-root 目录` 指定输出父目录。

新增的文本数据集见 [Symptom2Disease demo 数据卡](datasets/symptom2disease_demo/DATASET_CARD.zh-CN.md)，
其中包含导入、校验和运行方法。

[MIMIC-CXR 三例真实任务示例](datasets/mimic_cxr_demo/README.zh-CN.md) 包含 7 张真实胸片和完整数据文件，
无需下载 NAS 数据即可启动 chat/run/eval。
新增的 [MIMIC-CXR 数据卡](datasets/mimic_cxr/DATASET_CARD.zh-CN.md) 说明授权数据的本地导入、
AutoMedBench findings-only 任务适配、已配置的 API 模型和轻量报告评分。
通过 `bash scripts/run_mimic_cxr.sh --help` 查看 import/run/eval 脚本用法。
小型 demo 按来源访问条款用于私有仓库协作；全量数据和运行记录保存在受控 NAS 或被忽略的 `local_data/`。

[PathVQA 数据卡](datasets/pathvqa/README.zh-CN.md) 说明固定的 Parquet 来源、图像问答导入、
二元/开放答案的简单评分，以及固定 100 例的 AMA 基线。真实图像、答案和逐题记录留在受控存储。

运行目录保存实际提示、模型配置、数据哈希、预期轮次、逐条消息来源、原始回复、
工具调用 ID/结果和终止原因。图像只记录路径，不把 base64 写进日志。
普通追问和数据集材料在日志里分别为 human / dataset，发给模型时都是 user。

`chat` chat模式下没有关于decision格式的prompt指引，作为交互和数据集观察用。

`run` 的 JSON 无效时保留原文、记失败，不追加纠错对话。
API 错误或调用上限终止当前样本，继续下一例；Ctrl-C 保存后停止整个批次。
失败和缺失回答不会从评分分母中消失。部分失败时 CLI 返回非零状态，仍可独立 eval。

`eval` 才读取参考答案和评分配置，只生成 `metrics.json`；
评测前检查可见数据是否已改变。历史实验记录保留，但需要重新运行才能交给新评测器。
详见 [字段说明](docs/ama-dataset.zh-CN.md)。

模型原文保留在 `decisions.jsonl`，参考原文在数据集的 `targets.jsonl`，按样本和轮次 ID 对照。
词重合与 CUI 重合不是临床正确率。



## Search 搜索实验室

访问 `http://127.0.0.1:7860/search`。选择测试病例和搜索深度（0–32），可比较
语义答案集中度、完全匹配集中度、证据充分度与 Oracle。depth=0 运行普通工具 Agent，
depth=1 每步选择；更深的搜索在候选块末尾评分并提交最高分的路径。
图像工具通过配置好的 SII 端点读取单图。Embedding 仅由语义指标和 Oracle 评分器使用。

「候选、评分与预算」可设置候选数、每候选后续路径数、评分采样数、最大提交步数、请求并发和模型请求总预算。新运行默认 8 候选、1 路径、每状态 8 个评分答案、32 步，以及配置中的官方 Thinking 参数。候选是从同一已提交状态出发的独立行动轨迹，最多前进 depth 步；评分答案则是基于候选末端证据的独立直接作答，不调用工具、不写回 Agent 历史。初始状态也独立评分一次。默认每轮最多 8×1×8＝64 次评分作答，另加 Agent 与工具请求，起始评分另需 8 次；后续路径数只在 depth>1 时生效，Oracle 终态直接评价实际最终答案。「第 01 轮选择」是决策轮次，「候选轨迹 1」是本轮的候选编号，不代表工具类别，也不保证各候选行动不同。

语义集中度 `semantic_concentration` 不使用标准答案：先用 8100 的 all-MiniLM-L6-v2 编码本状态的唯一规范化诊断，计算两两余弦相似度。对于每个候选语义中心 a，累计 `count(b) × max(0, (cos(a,b)−τ)/(1−τ))`，取最大的支持总量再除以请求的评分答案数 N。相同答案支持为 1，余弦低于 τ 的答案支持为 0，格式失败仍在分母中并贡献 0。τ 默认 0.8，可在页面或 `--semantic-similarity-floor` 中调整；这是实验参数，不是经过医学验证的同义词界限，相关疾病、亚型和缩写仍可能被误判。不会通过传递聚类把一串间接相似答案合并。原完全匹配分数、语义中心、每答案相似度与软支持、两两相似度矩阵及实际 embedding 请求/响应均保存；界面可按需展开。它衡量答案聚集程度，不是诊断正确率或校准概率。

终止候选使用实际最终答案 A 作为固定锚点：`score_end = sum_i K(cos(embed(A), embed(probe_i))) / N`，K 沿用上面的阈值线性软支持，默认 N=8。A 仅交给 embedding 评分器，不写入探针输入；8次独立作答均使用终止回答之前的历史，包括当时已获得的工具结果，不包含终止回答及其reasoning。不会把 A 换成得分更高的采样答案。非终止候选和初始状态仍取最大语义支持。返回的 `score` 为参与路径选择的真实分数，`semantic_score_mode=terminal_answer_support` 与 `terminal_answer_support_cosine_v1` 标明终止评分；`semantic_concentration` 另保留不指定锚点时的集中度，仅供诊断，不用于终止候选选择。记录同时保存实际原文答案、归一化锚点、各样本支持及 `probe_context=before_terminal_answer`。无效采样仍占固定分母、贡献0；全部无效或embedding失败则评分不可用。Oracle和其他metric的规则未改变。

四个本地 Qwen 端口共享 Agent、评分探针和视觉请求；Oracle 与语义集中度都使用 8100 的 MiniLM，启动评分前验证 embedding 可用。语义评分服务失败会明确标记评分不可用，不静默退回完全匹配。原图只存在工具环境，Agent 收到全部图片 ID；标准诊断只进入 Oracle 评分器及运行后的对照，不进入 Agent、普通语义评分器或探针历史。命令行可用 `--metrics semantic_concentration --candidates 8 --eval-samples 8`，默认批量 metric 列表仍保留原三个，避免无意新增实验组。历史实验、已完成结果和运行中任务的参数均不因新默认值而改写。

终止条件为选中终态（模型停止调用工具并返回可解析的 `Final diagnosis:`）、最大提交步数、模型请求预算、无可评分候选、错误或手动取消。没有分数平台期自动停止，也没有总时长限制；单请求超时 600 秒。取消停止新派发，并等待在途调用收尾。手动测试可主动调低最大提交步数和请求预算；评分请求也包含在总预算里。

候选树展示真实执行进度、末端评分和已提交路径；点击候选可查看动作、工具参数/结果、实际 API 输入、模型原始 reasoning、评分分布与逐次采样。Reasoning 在响应返回后出现。刷新页面不会重跑模型，可以从历史恢复查看。停止是协作式的：立即停止新派发，等待已发出的请求返回并保存。

点击候选卡片默认打开「动作与工具」，重置详情滚动位置，优先成对展示工具调用与返回正文；完整结果按需读取，不只显示600字预览。读图正文中的转义换行会解码，引用ID保留；空数组明确标0条，错误和等待返回状态单列。模型请求、响应及Reasoning放在可展开区域，仍可查看原始结果和metadata。切换到「评分采样」可查看终止答案锚点及独立探针对它的逐条支持。

每次运行独立保存在 `runs/ui/search/<运行ID>/`，含 `report.json`、`initial_input.json`、原图副本、完整 `trace.jsonl`、检索重试事件、`provider/` 下的实际压缩请求及原始模型响应，以及搜索 `result.json`。轻量事件索引用于增量更新页面，完整内容按需加载；运行结束后可以导出 ZIP。服务重启会把未完成运行标为 interrupted，保留已有记录，不自动重抽。旧批量实验目录不变。

评分探针的答案提取器 `explicit_answer_v2` 支持 JSON、代码围栏、解释后的独立 JSON，以及显式 `Final diagnosis:` / `Answer:` 字段。JSON 后附诊断行时必须在大小写、标点和空格归一化后一致；不会用同义词或标准答案调和冲突。只对单字段 JSON 的单个缺失结尾引号或大括号做有限修复，并记录 `extraction_method`；未完成字符串、冲突/重复字段、工具调用和仅 reasoning 的响应仍无效。证据充分度仍必须提供合法数值，不修补分数。版本保存在新运行报告和评分事件中；历史评分不覆盖。

AI Studio 固定版本的 ModelHub 本地盘下载与四副本部署见 [部署说明](docs/qwen35-aistudio-deployment.zh-CN.md)。

Search 在真实任务开始前，通过当前原 H20 实例的 SSH 核实并停止 `gpu_load_test.py`；结束后仅在无其他本地实际任务、无未知 GPU 进程且四卡连续两次空闲时尝试恢复。该处理只随单次 Search 启停执行，不是定时监控。连接或任务身份无法核实时不会强行操作。
