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
默认没有工具和格式纠正对话。普通请求及 research 子 agent 的恢复策略见各自说明。
`--max-calls 8` 是每条输入的模型调用上限；`--timeout 60` 是单次请求超时秒数。

## 相似胸片检索工具

通过 `--tools src/ama/image_search_tools.py` 启用与当前病例绑定的
`image_search(image_id, top_k=5, dataset=None, modality=None)`。
工具把当前可见图片 ID 通过 SHA256 清单映射到服务端路径，再调用 MedHEB API，
返回原始参考报告/标签、来源、余弦相似度和可引用证据 ID，不上传本地图片、不直接连接 Qdrant。
配置 `MEDHEB_SEARCH_URL`、`MEDHEB_QUERY_LOOKUP` 和 `MEDHEB_SEARCH_KEY`
（或使用 `MEDHEB_SEARCH_KEY_FILE`）。通过 `--retrieval-config` 固定检索范围和数量，
通过 `--retrieval-mode off|tool|prefetch` 选择不开启、自主调用或提前检索。
连接、配置和本地测试见[使用说明](docs/image-search-tools.md)。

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

固定版本导入、AutoMedBench heuristic 评分、原论文对照与固定200题实验结果见
[VQA-RAD 说明](docs/vqa-rad.md)。全量与固定100条数据包已存放在实验室 NAS
`/mnt/nas/data/processed/VQA-rad`（需内部访问权限）。仓库的 `datasets/vqa_rad_demo` 包含三条真实样本；全量数据和运行记录保存在仓库外。

运行目录保存实际提示、模型配置、数据哈希、预期轮次、逐条消息来源、原始回复、
工具调用 ID/结果和终止原因。图像只记录路径，不把 base64 写进日志。
普通追问和数据集材料在日志里分别为 human / dataset，发给模型时都是 user。

`chat` chat模式下没有关于decision格式的prompt指引，作为交互和数据集观察用。

`run` 的 JSON 无效时保留原文、记失败，不追加纠错对话。
API 错误或调用上限终止当前样本，继续下一例；Ctrl-C 保存后停止整个批次。
失败和缺失回答不会从评分分母中消失。部分失败时 CLI 返回非零状态，仍可独立 eval。

`eval` 才读取参考答案和评分配置，只生成 `metrics.json`；
评测前检查可见数据是否已改变。自由作答协议一致的记录可以重新评测，展示过四个候选项的 CDM 实验需重新推理。

`eval.json` 或 `--scorer` 选择评测配置。各项指标在 `scored.aggregate` 中独立记录总分、分母和均值，不设主次。

- `classification` 在合法标签集合中匹配单个答案，供 Symptom2Disease、单选题和 Yes/No 题使用。
- `keyword_match` 匹配开放回答中的关键词。[MIMIC-CDM](docs/mimic-cdm-open-benchmark.md) 使用诊断同义词表，否定或同时命中多个病种时记零分。
- `ama eval RUN --judge-model MODEL` 为开放回答增加 `llm_judge`，跳过二元题。默认使用 `rubric`，四级风险模式使用 `--judge-mode medval_risk`。[VQA-RAD](docs/vqa-rad.md) 需额外指定 `--scorer open_qa`。

新增指标时实现 `BaseMetric.evaluate`，将实例交给 `Evaluator`。例如 `Evaluator([KeywordMatch(), LLMJudge(model)])` 会在调用 `evaluate(prediction, reference, question=question)` 时分别返回两项结果。
详见 [字段说明](docs/ama-dataset.zh-CN.md)。

模型原文保留在 `decisions.jsonl`，参考原文在数据集的 `targets.jsonl`，按样本和轮次 ID 对照。
词重合与 CUI 重合不是临床正确率。
