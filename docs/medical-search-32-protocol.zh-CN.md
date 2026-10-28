# 32 例、双模型搜索工具实验

用户确认每种疾病 8 例，共 32 例；使用 Qwen 和 DeepSeek。GLM 因额度不足按用户要求暂不运行。

- 数据来源：NAS 已处理 MIMIC-CDM 数据。
- 队列：seed 43，四种疾病均衡抽样；排除先前 seed 42 的 8 个先导病例。
- 数据位置：`local_data/search-verify-32-seed43/`，本轮使用 `mimic_cdm_open_full_info`。
- 模型：`qwen36-dashscope`（阿里云，`QWEN_API_KEY`）和
  `deepseek-v4.1-flash-1017`（DeepSeek 官方，`DEEPSEEK_API_KEY`）。
- 每模型每病例分别运行 baseline 和 search，总计 128 次病例运行。
- 两组使用相同完整病例、任务说明，temperature 0、120 秒模型请求超时、最多 8 次模型调用。
- baseline 不加载工具；search 提供四个工具，自主选择是否使用。
- 使用更新后的 PubMed 工具描述：简短关键词或检索式；提示自然语言否定、数值阈值和空结果的限制。
- 本轮不自动改写检索词，也不改变工具返回协议。
- 记录工具定义、模型配置和检索代码/索引/病例文件哈希，拒绝混合不同设置续跑。
- 记录每轮参数和完整响应；非空、空列表、错误分开计数，不自动把非空结果判成医学上有价值。
- 模型接口失败时停止该模型，保留记录；成功生成的答案不因未匹配标准标签而重试。

运行命令（分别为两个模型执行）：

```bash
PYTHONPATH=src /opt/homebrew/anaconda3/envs/aignite-medical/bin/python \
  -m scripts.medical_search_pilot \
  --dataset local_data/search-verify-32-seed43/mimic_cdm_open_full_info \
  --out runs/medical-search-32-models/qwen36-dashscope \
  --model qwen36-dashscope

PYTHONPATH=src /opt/homebrew/anaconda3/envs/aignite-medical/bin/python \
  -m scripts.medical_search_pilot \
  --dataset local_data/search-verify-32-seed43/mimic_cdm_open_full_info \
  --out runs/medical-search-32-models/deepseek-v4.1-flash-1017 \
  --model deepseek-v4.1-flash-1017

PYTHONPATH=src /opt/homebrew/anaconda3/envs/aignite-medical/bin/python \
  -m scripts.medical_search_report runs/medical-search-32-models
```

上述模型命令可在相同配置下续跑。报告位于输出目录的 `comparison.md`，
逐次检索索引位于 `retrieval-index.md`，每例原始响应位于该例运行目录的 `retrieval.json`。
未完成时报告只表示进度。先前 8 例用旧工具说明且病例不同，不用于判断新版说明的因果效果。
