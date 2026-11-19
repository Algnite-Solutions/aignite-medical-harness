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

脚本默认加载 `src/ama/medical_tools.py`，工具执行器运行在本机。当前仅启用 `analyze_images`：

| 工具 | 执行方式 |
|---|---|
| `pubmed_search` | 已禁用，保留实现及历史记录 |
| `paper_fulltext` | 已禁用，保留实现及历史记录 |
| `clinical_trial_search` | 已禁用，保留实现及历史记录 |
| `analyze_images` | 本机执行工具，将图片发给 8001 的 Qwen3.5-9B，文字结果回传主 Agent |

`guideline_search`（医学指南检索）、PubMed、全文与临床试验检索均已按用户要求禁用，不再注册到 Agent，也不提供新测试入口；历史记录保留。自由聊天、病例测试、Search和默认CLI工具文件均只暴露图片分析。后端拒绝手工提交其他工具名，勾选框不能重新启用它们。下面的检索说明仅介绍保留的历史实现。

临床试验检索现在限制疾病命中注册 `Condition` 字段；指定药物时还要求命中注册干预名称或别名，并按相关性排序。省略状态会包含已完成或状态未知的研究；寻找招募候选时应指定 `RECRUITING`。返回的状态、更新时间和入组条件来自注册快照，不构成个人入组判断。PubMed 若报告部分查询词被忽略，会明确返回查询问题，避免把改写后的检索结果冒充原问题的答案。

`scripts/audit_tool_accuracy.py` 提供真实来源核对：将文献和试验字段与另行获取的官方原始记录比较，检查全文章节、截断及无结果场景。可用 `--only` 或 `--case` 限定范围；`--vision` 额外保存三张 ROCO 示例和合成控制图的模型输出供人工复核。执行前设置本地模型密钥环境变量、网络代理和 `NO_PROXY=127.0.0.1,localhost`，再运行 `.venv/bin/python scripts/audit_tool_accuracy.py --output local_data/aistudio/accuracy_audit --vision`。不要把来源一致性、调用链通过率或这几个影像样本当作医学诊断准确率。

启动时会打印实际模型和 `[tools]` 列表；聊天提示也使用这份列表。
`--tools 其他文件.py` 可替换默认工具。原生 `.venv/bin/ama` 仍需显式传 `--tools`。
已有终端中的聊天不会自动加载新代码，请先 `/quit` 再用上面的命令重启。

主 Agent 和图像专家使用 [Qwen 官方通用 Thinking 采样配置](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices)：
`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`。
`max_tokens=32768` 同时覆盖 reasoning 和回答；启动脚本的请求超时默认为 600 秒，
可用 `--timeout` 覆盖，图像专家可用 `AMA_VISION_TIMEOUT` 覆盖。
这是官方通用配置，尚未做医学任务上的采样参数比较。

每次模型请求都有独立的 step 编号。`run` 和 `chat` 会按执行顺序展示
`[reasoning step N]`、`[tool call]`、`[tool reasoning step N]`（图像专家）、
`[tool result]` 与 `[assistant]`。展示的是 API 实际返回的 `reasoning_content`，
在该次响应返回后打印，再执行工具；没有返回 reasoning 时会明确标记，不补写内容。
图像专家缓存命中会标记为 `cached`，不算作一次新的专家推理。

运行目录新增 `trace.jsonl`：逐事件追加 step、时间、工具调用 ID、参数、结果、
原始 reasoning、结束原因和用量。模型响应在执行工具前落盘，工具返回后立即落盘。
`messages.json` 保留主 Agent 原始 reasoning；图像专家完整 reasoning 只进入 trace 和终端，
其分析文字作为工具结果交回主 Agent。达到 token 上限时保留部分输出并标记错误，
不会执行被截断的工具调用或把仅有 reasoning 的响应当成最终回答。

图像专家默认别名为 `qwen35-b`，可在 `.env` 或环境中设置 `AMA_VISION_MODEL`、
`AMA_VISION_CONFIG` 改选。每次接收一张已释放图片和查询，不继承主 Agent 历史；
相同查询和图片内容在本病例内命中缓存，未来轮次或其他病例的图片不可请求。
主 Agent 不接收图片像素，只收到证据 ID；必须调用 `analyze_images` 让远端视觉专家读图，文字结果再回传。
指南内置索引目前只有一项 CKD 条目，不能视为完整知识库；联网失败会在工具结果中标明。
联网工具默认使用你提供的 HTTP 代理 `http://127.0.0.1:13678`；
可在启动命令前设置 `AISTUDIO_TOOL_PROXY=direct` 直连，或用该变量指定其他代理。

也可先运行 `bash scripts/connect_aistudio.sh`，设置 `AISTUDIO_API_KEY=local`，
再直接执行 `.venv/bin/ama ... --model qwen35 --tools src/ama/medical_tools.py`。
`local` 是当前无鉴权服务的客户端占位值。
`bash scripts/connect_aistudio.sh 57607 status` 检查隧道和模型；将 `status` 改为 `stop` 关闭本脚本的隧道。

Embedding 服务同时转发到 `http://127.0.0.1:8100/v1`，模型名 `all-MiniLM-L6-v2`，
384 维、mean pooling；当前 Agent 主循环不调用 embedding。
远端 Qwen 服务需启用 `--tool-call-parser qwen3_coder --reasoning-parser qwen3` 才能执行工具循环。
2026-10-22 已在两个副本验证文本工具调用、多轮追问及工具返回图像；ROCOv2 图像样本和
Symptom2Disease 文本样本也已通过原生 `run` 与 `eval` 流程。这些检查确认接入可用，不代表医学能力评测。
实际 GPU 工作前应停止远端 `/ossfs/workspace/gpu_load_test.py`；空闲后再开启，避免与推理争抢算力。

## 本地测试界面

在仓库根目录启动，然后打开默认地址 `http://127.0.0.1:7860`：

```bash
bash scripts/run_ui.sh
```

新建会话后可手动输入文字、上传本地 PNG/JPG，或载入 ROCO 示例图片，
查看主 Agent 的回答、reasoning、工具参数和结果；图像工具仍调用远端模型。
会话创建时可选择模型、thinking、温度、调用上限和启用的工具。
同一会话忙碌时不能再次发送，等待本轮完成后再追问。

界面按步骤展示响应：模型返回完整响应后才显示 reasoning 和回答，**不是逐 token 流式输出**。
原始消息和事件记录保存在 `runs/ui/`，可导出会话记录；重启后已有记录作为只读历史查看。
界面不会自动管理远端占卡程序，推理前仍需确认占卡程序已经停止。

从顶部“工具测试”进入 `http://127.0.0.1:7860/tools`，可以单独测试当前启用的四个医学工具，
或按顺序全部运行。每个用例会新建 Agent 会话，由模型发起一次真实结构化工具调用，
执行工具并把返回内容交回模型，再检查最终回答是否引用了本次结果。
可修改工具的 JSON 参数；图像测试可上传 PNG/JPG，或使用仓库内的 ROCO 示例。
图像参数中的 `image_ids` 一次指定一个已上传图片 ID，例如 `["image-1"]`。

结果页展示每项检查、主模型与图像专家实际返回的 reasoning、调用参数、原始工具结果和最终回答。
没有调用工具、参数不一致、工具报错或返回空结果、未引用返回证据等均不能判定通过。
这里的“通过”验证调用与证据回传链路，不代表医学内容正确。
批次报告保存在 `runs/ui/tool-tests/<运行 ID>/report.json`；各用例的完整会话继续保存在
`runs/ui/<会话 ID>/`，可从页面下载包含报告和所有会话记录的 JSON。
历史报告可在重启后查看；运行中被重启打断的任务会标记为中断，需要重新运行。

从顶部“病例测试”进入 `http://127.0.0.1:7860/medthink`，可选择本地
`datasets/MedThinkVQA/test.parquet` 中的病例，查看病史、简答问题和图片，再通过工具读图运行完整 Agent。
运行时仍可搜索、切换和浏览病例；后台测试继续执行，通过“查看运行”返回。前一测试完成后才能提交下一次测试。
支持搜索病例、上一例/下一例、随机选择、图片放大及逐张勾选直接附图；始终向视觉工具环境提供全部图片，最多 49 张、合计 24 MiB，
超限时明确报错，不自动丢图。需通过 `pip install -e '.[web]'` 安装 PyArrow >= 23。

主 Agent 默认只接收病史、简答问题、全部图片证据 ID 与附加要求，不接收图片像素或候选选项。
图片勾选仅控制是否将原图额外直接附给主 Agent（默认全不选，API 字段 `agent_image_indices`）；
清空勾选不会删除 ID，也不改变工具环境的图片范围。`analyze_images` 始终可以按 ID 读取本例任一原图。
工具复选框可自由勾选，只决定向 Agent 暴露哪些工具；不删除环境中的图片。
标准答案、病例标题、讨论和图注不进入模型历史；
影像描述可能直接包含诊断，因此默认关闭，可显式勾选加入输入。
结果页对照 Agent 最终回答与标准答案，展开标准讨论，并显示真实 reasoning、工具调用及结果。
不进行选项匹配或医学名称的字面判分，中文诊断、英文标准诊断与讨论供人工对照。
模型连接失败或中断也不当作答错。旧选择题记录只作为历史保留，不改写。
Agent 自主选择是否、何时调用工具；不强制首步读图，不要求读取全部图片。不调用工具也可以结束回答，
但必须区分已见影像与未读 ID。实际工具调用、直接附图及尚未查看的图片都会记录。
病例测试默认每轮最多32次模型调用；这是上限，不是强制步数。
运行中展示当前模型/工具阶段、阶段耗时、已读图片数、最近同步时间；Reasoning 在完整响应返回后展示，单次请求超时600秒。
页面可编辑基础 System prompt，并查看本次实际发送的完整 System prompt、工具定义与用户提示词。
病例默认 System prompt 使用简洁的通用分析原则，不包含工具名称；工具用法由独立的 tools 定义提供。
图片输入只列一次完整 ID 清单和一个调用示例。生成参数不拼入提示词预览，只在原始 API JSON 中展示。
内置模型提示词全部使用英文，主 Agent、CLI 和视觉专家默认使用英文回答。
病例简答以 `Final diagnosis: ...` 结尾；历史中文诊断行仍能读取，历史消息与请求不会被改写。
点击运行后，结果顶部先展开「Agent 原始输入 · 完整拼接」：按实际 API 消息顺序展示完整 system、用户文本及图片 ID，
再展示工具定义。可展开原始请求 JSON 查看生成参数（含 Thinking、采样参数和实际 tool_choice）；它是客户端实际发送的请求体，
不包含 Authorization 密钥，也不模拟服务器内部 chat template。每个 Step 另有该步完整 API 输入。
请求在网络调用前记录，模型等待或失败时也能查看。首个请求存为 `runs/ui/<运行 ID>/initial_request.json`，
全部请求作为 `model_request` 事件写入同目录 `trace.jsonl` 并包含在导出中。旧运行未捕获的请求明确标记为未记录。
报告保存在 `runs/ui/medthink/<运行 ID>/report.json`，包含源文件 SHA-256、实际提示词、选图映射与判定；
原图副本、完整消息、模型调用与事件记录保存在 `runs/ui/<运行 ID>/`。可查看历史、导出 JSON；
每次测试是独立、只读的评测会话，重新运行不会沿用上一例上下文。

界面与判定逻辑的离线回归测试（使用确定性假模型与工具数据）可执行：

```bash
.venv/bin/python -m pytest tests/test_web.py tests/test_web_tool_tests.py tests/test_web_medthink.py -q
```

页面上启动的测试会访问当前配置的真实模型与工具服务；另有
`tests/test_medical_tools_e2e.py` 的可选真实 API 测试，通过 `RUN_API_TESTS=1` 启用。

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

在独立工作区中可通过 `AMA_MEDTHINK_TEST_PARQUET` 指向已有的 MedThinkVQA 测试文件。MedAgentBench 的固定样本和评分器可通过 `AMA_MEDAGENTBENCH_SOURCE` 指向现有目录。Web 界面读取这些数据，运行结果写入当前工作区的 `runs/ui`，也可通过 `--runs-root` 指定。安装 Web 与本地分析依赖时，使用 `python -m pip install -e '.[dev,web]'`。


本地前端顶部新增 **Search 搜索**，地址为 `http://127.0.0.1:7860/search`。从 720 个 MedThinkVQA 测试病例选择一例，选择语义答案集中度（默认）、完全匹配答案集中度、自报告证据充分度或 Oracle 标准答案相似度，并输入 0–32 的搜索深度。depth=0 是无评分的普通工具 Agent；depth=1 每一步选择；更大深度在块末端评分，选择最高分路径整段提交，终态与剩余步数可缩短块长度。

前端默认模型为 **Qwen3.5-9B · 4 GPU 共享池**。`ama.json` 顶层 `web_pool` 仅配置保留的 H20 实例（workflow_63360322）的8000–8003转发；被回收实例的48000–48003已移除，启动脚本不再连接它。聊天、病例测试、工具测试与Search的Agent/图像专家/评分请求共用同一个池，按在途数量选择副本，平局轮转。全前端总并发16、每副本最多4个请求；Search默认16请求并发、8候选、每状态8次评分。健康检查只访问这4个副本，日志保留每次实际端口；短暂连接/429/5xx失败会避开故障副本并按原预算重试，不重抽已返回答案。历史运行保留当时的真实端口记录。

第一次实际任务开始前并行核验两台实例身份并释放占卡；只有占卡释放和服务健康都通过的端口才接收请求。一个实例不可用时可使用另一实例；全部前端任务结束后分别检查空闲并恢复占卡，有实际批量任务时跳过。没有定时监控。`scripts/run_ui.sh`尝试建立两台机器的独立转发，单台连接失败不会阻止查看前端与历史。

当前工具环境仅提供 `analyze_images`；检索工具在注册和请求校验层均禁用。历史全工具实验及其冻结源码、原始记录不改写。Embedding仍作为所选metric的内部评分器使用，不作为Agent工具暴露。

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
