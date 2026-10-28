# 8 病例 MEDAI avg@8 实验

按用户最新要求：8 个病例，temperature=1.0，Qwen + DeepSeek，均使用 `.env` 中的 `MEDAI_API_KEY`。新实验独立于此前官方接口、temperature=0 的结果，不能直接合并成同一组准确率。

## 固定设置

- 模型：`qwen36-nothink`（服务模型名 `Qwen3.6-27B`，`enable_thinking=false`）和 `deepseek-v4-flash`（服务模型名 `Deepseek-v4`）。服务端实际版本以供应商部署为准。
- 每种疾病从既有 32 例数据集顺序取前 2 例，不参考历史答题结果。
- 每病例：无工具、有工具各独立运行 8 次，共 8 × 2 模型 × 2 组 × 8 = **256 次病例运行**。每次新建模型会话，不共享病例历史。
- temperature=1.0；max_tokens=8192；每次病例至多 8 次模型调用，搜索组第 8 次禁用工具并要求最终答案。
- 有工具组提供 4 个文本工具：PubMed、指南、论文全文、临床试验；不增加影像工具。模型可自行决定是否检索。
- 指南默认自动获取所有返回记录的可访问 XML 正文；取消摘要 800 字和正文默认 20000 字截断。正文不包括参考文献、补充材料、图片表格单元格；无法获取时明确返回错误。HTTP 下载仍有 4 MiB 上限，超出报错而非截断。

| 疾病 | 病例 ID |
|---|---|
| appendicitis | 28282057、27258709 |
| cholecystitis | 20334898、29553469 |
| diverticulitis | 29475559、27794752 |
| pancreatitis | 23128565、21111022 |

## avg@8 的计算

对每个病例，计算 8 次独立答案中正确的比例，再对 8 个病例取平均。例如答对 5/8 次，该病例得分 0.625。**不是 8 次中任意一次正确就算成功**，也不是每次病例内部的 8 轮工具调用。

每个模型、每个实验组有 64 次计划运行。完整结果的 avg@8 等于正确次数 / 64；同时报告完成数、API 错误和其他异常。失败不能悄悄删除后更换分母。未收齐 8 次时不报告完整 avg@8，仅显示当前完成进度和已完成样本正确率。非限流 API 错误会停止批次并保留日志。HTTP 429 在同一条请求上最多重试两次（等待 30/60 秒），不重新生成已有答案。

标签仅用于固定分层和评分，不进入模型输入；继续沿用既有自动诊断匹配器，因此答案未匹配仍需结合最终诊断及原始病例人工复核。

## 运行与结果位置

脚本：`scripts/medical_search_avg8.py`。默认串行运行，沿用工具进程内的 NCBI 限速。实验 manifest 保存源文件散列、模型配置和固定病例；配置变更拒绝续跑混入。密钥只从指定 `.env` 加载，不写入配置快照。

输出目录：`runs/medical-search-avg8-medai-8cases-t1/`。

- `experiment.json`：固定协议、病例、代码散列；
- `models.json`：temperature=1.0 配置，只记录密钥环境变量名称；
- `status.json`、`summary.json`：进度与汇总；
- `<模型>/rep-01` 至 `rep-08`：每次重复的模型消息、工具参数/结果、最终答案与评分。

启动命令（在隔离集成工作区运行）：

```bash
PYTHONPATH=src /opt/homebrew/anaconda3/envs/aignite-medical/bin/python scripts/medical_search_avg8.py \
  --dataset /Users/cathery/Documents/coding/aignite-medical-harness/local_data/search-verify-32-seed43/mimic_cdm_open_full_info \
  --env-file /Users/cathery/Documents/coding/aignite-medical-harness/.env \
  --out runs/medical-search-avg8-medai-8cases-t1
```

## 启动前验证

离线回归：362 passed、28 skipped；另排除两个缺少本地依赖的影像测试文件（Pillow/pyarrow）。两个 MEDAI 模型均接受新工具定义及 `tool_choice=none`，返回 OK。真实 Europe PMC 的 PMC10315959 返回约 27652 个正文/摘要字符，`truncated=false`，包含 Tokyo / systemic 相关内容；原先默认全文调用会在 20000 字符截断。

## 首次限流与续跑

首次批次在第 14 次病例尝试遇到 HTTP 429 后停止；当时 12 次正常完成，另 1 次模型返回空答案、1 次接口错误。最小请求复查已恢复 HTTP 200。续跑保留全部 14 次原始记录，失败也不覆盖；后续模型请求间隔至少 12 秒。仅运行脚本发生运维修改，模型、病例、提示词、工具和评分未变，旧源文件散列及续跑原因记录在 `operational-resumes.jsonl`。续跑进程 PID=15654（仅启动时参考，以 `status.json` 和新增结果为准）。
