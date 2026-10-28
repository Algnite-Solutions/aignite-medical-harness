# 预算耗尽两例：修改与重跑结果

## 本次修改

1. PubMed 工具和 query 参数说明再次强调：从约 2–3 个核心概念开始，不要把症状、部位、化验数值和排除条件堆进一条查询。
2. 新增 `--reserve-final-call`：总预算仍为 8 次模型调用，前 7 轮允许检索，第 8 轮保留作答。
3. 若到达最后一轮，在完整已有工具结果之后添加最终作答提示，并在接口层发送 `tool_choice="none"`。
   最后一轮不再执行任何新工具请求；若服务违反该参数仍返回 tool_calls，明确报错而不继续执行工具。
4. 可以提前回答。证据不足时可说明不确定性或弃答，不要求强行给出确定诊断。
5. 该行为由选项启用；此次重跑已启用，并记录在 settings 和每例 manifest 中。

## 重跑范围与结果

只重跑 Qwen 原先 `call_limit` 的两个搜索组病例，模型与数据集不变。
输出单独保存在 `runs/medical-search-budgetfix/qwen36-dashscope/`。
原 32 例实验结果、原始轨迹均保留，未替换为本次选择性重跑结果。

| 病例 | 数据集标签 | 原搜索组 | 重跑答案 | 模型调用 | 自动匹配 |
| --- | --- | --- | --- | --- | --- |
| 29553469 | 胆囊炎 | 8 轮后未作答 | Symptomatic cholelithiasis（症状性胆囊结石） | 5 轮 | 否 |
| 23804111 | 憩室炎 | 8 轮后未作答 | Acute diverticulitis（急性憩室炎） | 2 轮 | 是 |

两例均提前作答，所以本次真实重跑没有触发第 8 轮禁用工具的分支。
该分支已通过模拟测试验证：7 次取证后，第 8 次携带完整第 7 轮结果、禁用工具并作答；
另有接口参数测试验证 `tool_choice="none"` 发到服务端。

完成率为 2/2，自动标签匹配为 1/2。不能说两例诊断都改善，也不能由这两例估计总体准确率提升。
本次同时修改了工具描述及收尾策略，且模型可能产生不同输出，无法把提前完成单独归因于某一项修改。

## 实际检索

### 病例 29553469

1. guideline_search：`acute cholecystitis diagnosis criteria ultrasound negative`，非空。
2. guideline_search：`Tokyo Guidelines acute cholecystitis diagnosis`，非空。
3. pubmed_search：`acute cholecystitis diagnosis negative ultrasound leukocytosis`，非空。
4. paper_fulltext：PMID `37525805`，max_chars=5000，非空。
5. 模型提交症状性胆囊结石的答案，与数据集胆囊炎标签未匹配。

### 病例 23804111

1. pubmed_search：`diverticulitis splenic flexure OR descending colon`，retmax=5，非空。
2. 模型提交急性憩室炎的答案，匹配标签。

本次合计 5 次工具调用均非空；这只表示取得文本，不自动等同于证据相关或支持结论。

## 复现命令

```bash
PYTHONPATH=src /opt/homebrew/anaconda3/envs/aignite-medical/bin/python \
  -m scripts.medical_search_pilot \
  --dataset local_data/search-verify-32-seed43/mimic_cdm_open_full_info \
  --out runs/medical-search-budgetfix/qwen36-dashscope \
  --model qwen36-dashscope \
  --episode 29553469 --episode 23804111 \
  --arms search --reserve-final-call
```

普通 CLI 也可以添加 `--reserve-final-call --max-calls 8` 启用此策略。

## 验证

- Agent、模型客户端、CLI、搜索工具和实验脚本相关测试：100 passed。
- 全量测试收集受到当前环境缺少 Pillow、pyarrow 阻碍；不安装新依赖，排除对应两份测试后：325 passed，16 skipped。
- `git diff --check` 通过。

逐例轨迹：

- [29553469 完整模型与工具交互](../runs/medical-search-budgetfix/qwen36-dashscope/search/20261028T064520-e5ab380c/messages.json)
- [23804111 完整模型与工具交互](../runs/medical-search-budgetfix/qwen36-dashscope/search/20261028T064701-e293730d/messages.json)
