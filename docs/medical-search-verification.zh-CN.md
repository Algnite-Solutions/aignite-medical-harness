# 搜索工具联网验证与 MIMIC-CDM 对照试验

## 已完成的联网验证（2026-10-28）

搜索工具来自 `origin/fact-info-search-tools`，提交
`4b8633419c70b28a097aa782e25c27123a337415`。保留当前分支，导入了三个实现/索引文件、工具说明和相关测试/fixtures。

```bash
RUN_MEDICAL_TOOLS_LIVE_TESTS=1 PYTHONPATH=src \
  /opt/homebrew/anaconda3/envs/aignite-medical/bin/python -m pytest \
  -q tests/test_medical_tools_api.py -k 'not deepseek' --tb=short
```

允许外网访问后，结果为 **12 passed, 4 deselected（61.31 秒）**。
包括四个工具的公共接口、四种疾病的在线指南检索（空本地索引），以及四篇参考指南的诊断章节读取。
这证明本机在本次测试中能够访问这些接口，不证明诊断效果。公开指南响应保存在忽略目录 `tmp/guideline-review/live/`。

## 配对病例试验

NAS 已通过 WebDAV 挂载，源目录为：
`/Volumes/10.214.105.104/data/processed/mimic-iv-ext-clinical-decision-making`。
从 full-info 和 interactive 处理数据中以 seed 42 每种疾病抽取 2 例，共 8 例，
保存于忽略目录 `local_data/search-verify-pilot-seed42/`。未修改 NAS。

第一轮使用 full-info 视图，固定模型 `qwen36-dashscope`（阿里云 `qwen3.6-27b`，
使用 `.env` 的 `QWEN_API_KEY`）、病例顺序、相同任务说明、temperature 0、
模型请求超时 120 秒、每例最多 8 次模型调用。唯一实验变量是是否加载四个搜索工具。
交替执行每例的 baseline/search 两组。搜索组自主选择工具，不强制每例调用四个工具。
工具检索只允许使用通用疾病/临床概念，最终 citations 继续使用病例证据 ID。

```bash
PYTHONPATH=src /opt/homebrew/anaconda3/envs/aignite-medical/bin/python \
  -m scripts.medical_search_pilot \
  --dataset local_data/search-verify-pilot-seed42/mimic_cdm_open_full_info \
  --out runs/medical-search-pilot-qwen36-dashscope --model qwen36-dashscope
```

相同命令可继续运行，跳过已完成项并重试未完成项。输出含配置、逐例完整轨迹、
单例评测、工具调用次数、token 使用及耗时。`summary.json` 是进度汇总；
试验完成前其分数不能作为最终对照结果。

最初 MedAI 的 `qwen36` 请求返回 HTTP 402；按用户要求切换到阿里云官方接口，
新试验使用独立输出目录，未混合旧接口失败记录。官方接口已成功返回病例答案。

完成后应逐例查看搜索是否相关、全文是否支持结论，区分“提供工具”和“实际调用工具”。
8 例仅为先导试验；本地指南索引恰好覆盖这四种疾病，因此结果还需区分本地和在线来源。

## 阿里云 Qwen 试跑结果

两组均完成 8/8 病例，结果目录 `runs/medical-search-pilot-qwen36-dashscope/`。

| 指标 | 无工具 | 提供四个工具 |
| --- | --- | --- |
| 自动诊断标签匹配 | 7/8（87.5%） | 6/8（75%） |
| 完成病例 | 8/8 | 8/8 |
| 实际使用搜索的病例 | 0 | 1/8 |
| 累计墙钟耗时 | 30.63 秒 | 84.66 秒 |

搜索病例调用 `guideline_search` 1 次、`paper_fulltext` 1 次、`pubmed_search` 5 次，
没有调用 `clinical_trial_search`。7 次调用没有返回 error，其中两次 PubMed 检索为空列表。
指南返回 3 条，全文读取返回 3 个匹配章节。该病例自动匹配正确，baseline 同病例也匹配正确。
该搜索病例共用满 8 次模型调用，最终成功完成。

自动评分未匹配的答案包括 `Symptomatic cholelithiasis`（搜索组一例）和
`Choledocholithiasis`（两组同一例）；这些输出被评分器标记为需要人工复核，
不能仅凭未匹配就断定临床错误。其余病例包含提供工具但未调用工具的情况，
因此两组分差不能直接归因于检索内容。temperature 0 下仍观察到同病例答案差异。

此外用 Qwen 对每个工具做了一次明确的公共查询调用，**4/4 通过**：
检查函数名、参数、调用 ID 配对、真实非空结果及最终答案使用返回字段。
日志位于 `runs/medical-search-qwen-function-calling/`。这与病例自主选择工具的试验分开记录。

现有证据支持四个工具和 Qwen function calling 可以连通；本轮未证明工具提高诊断表现。
