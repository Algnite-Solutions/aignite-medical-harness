# AgentClinic-MedQA 与 Notebook 试验

本试验用 AgentClinic 公开的文本 OSCE 病例验证 AMA 的导入、问诊、检查和评分，并比较同一医生模型加入 Notebook 前后的表现。病例固定为上游第 1–5 例用于开发，第 6–15 例用于评测。其余导入病例可供探索。 [正式版论文](https://doi.org/10.1038/s41746-026-02674-7) · [作者预印本](https://arxiv.org/html/2405.07960v5)

## 论文工具对照

| 工具 | 触发与输入 | 输出如何回到诊断流程 |
| --- | --- | --- |
| Zero-Shot CoT | 医生准备提交诊断时，提示根据已经取得的证据分步解释。 | 解释与诊断同时输出。 |
| One-Shot CoT | 给医生一个成功示例。正式版描述按当前病例的语义相似度选例。 | 把示例填入提示，医生在当前病例中参考。 |
| Reflection CoT | 图 5 报告了这一条件。Methods 描述的经验模块在确认诊断正确后提炼策略，并把策略和原始病例查询写入向量库。 | 经验模块在新病例检索相似经验并把它加到提示里。图 5 的 Reflection CoT 与这套流程的具体配置对应仍待核对。 |
| Adaptive RAG (Book) | 病例进行中，医生自主选择查询和教材库。 | 医生收到检索结果后继续问诊或诊断。 |
| Adaptive RAG (Web) | 病例进行中，医生自主选择查询和互联网资料库。 | 资料库包含 PubMed、StatPearls、Wikipedia 等来源。检索结果回到医生上下文。 |
| Notebook | 完成病例后，更新模型读旧笔记、当前病例对话、医生诊断和标准诊断，重写一份供后续病例使用的通用笔记。 | 后续病例读取最新笔记。作者预印本附录 M.2 的上限是 1,000 字符。 |

[正式版 Tool descriptions](https://pmc.ncbi.nlm.nih.gov/articles/PMC13324710/pdf/#page=10) · [图 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC13324710/pdf/#page=6) · [附录 L、M](https://arxiv.org/html/2405.07960v5#A12)

`ask_patient` 和 `request_test` 是模拟环境动作。作者的公开脚本展示了病人、检查、医生和裁判的循环。Notebook 的实现参考预印本提示词。试验在五个开发病例上滚动更新，进入评测后使用同一份冻结笔记。论文中的 Notebook 允许继续跨病例更新。 [公开脚本](https://github.com/SamuelSchmidgall/AgentClinic/blob/b6fbe22300e99a267a7ac94eaa465ab552eef741/agentclinic.py) · [Notebook 提示词](https://arxiv.org/html/2405.07960v5#A13.SS2)

## 导入和运行

从指定提交取得 `agentclinic_medqa_extended.jsonl`。导入报告记录 SHA-256、病例数量、开发和评测 ID，只有文件摘要与固定版本一致时才标注其上游提交。依据原始行号生成稳定病例 ID。 [固定版本数据](https://github.com/SamuelSchmidgall/AgentClinic/blob/b6fbe22300e99a267a7ac94eaa465ab552eef741/agentclinic_medqa_extended.jsonl)

```sh
ama import agentclinic-medqa --source SOURCE_JSONL --out local_data/agentclinic/medqa
ama agentclinic local_data/agentclinic/medqa --smoke --out local_data/agentclinic/smoke
ama agentclinic local_data/agentclinic/medqa --out local_data/agentclinic/notebook-pilot
```

`--smoke` 用一个开发病例验证真实模型链路。完整命令使用 5 个开发病例和两个各 10 例的评测组。默认医生、模拟角色和裁判都使用配置中的 `dgx-qwen36`，分别使用独立上下文。换模型时通过 `--model`、`--simulator-model`、`--moderator-model` 显式指定。输出目录需为新目录。试验结果保存在 `report.md` 和 `report.json`，每次诊断的 `messages.json`、`decisions.jsonl` 和 `diagnostics.jsonl` 位于对应 run 目录。

`episodes.jsonl` 只提供主诉。`agentclinic_roles.jsonl` 记录病史和检查资料，工具在收到当前病例的请求后调用对应模拟角色。`targets.jsonl` 单独供 Moderator 判分和开发阶段笔记更新。医生侧使用 AMA 原生工具调用和 JSON 诊断输出，最多 20 次医生模型请求。两组的医生提示都要求先问一个问题，之后由医生决定什么时候追加问诊、申请检查或提交诊断。Smoke 额外要求申请一次检查，以覆盖两个接口。模拟器只按请求返回资料。对未记录的检查，提示要求返回资料不可用。模拟器仍可能生成病例资料未支持的细节，抽查时应把输出和该病例的工具资料对照。

普通 `ama run` 可以用 `--tools src/ama/importers/agentclinic_tools.py` 做精确字段查找，`ama eval` 返回忽略大小写与空白后的标签精确匹配。研究试验入口 `ama agentclinic` 则用模型模拟角色和独立的语义 Moderator。两种评分分别报告。注册的本地 sample 可用于输入投影及离线验证，远程工具服务和共享回归执行留待后续接入。

## Toolbox 机制验证

使用作者公开 MedQA 的固定来源和独立开发集。Book 使用本地 MedRAG 教材 JSONL，Web 使用 PubMed E-utilities，只在核对为固定公开 MedQA 来源时开放。以下命令用评测名单中的前两例，在相同模型下验证基线与六个工具条件。教材分片放在本地数据目录。 [MedRAG 教材分片](https://huggingface.co/datasets/MedRAG/textbooks/blob/9c72838920a1323ffa867467d3f7aa7b36b0f994/chunk/InternalMed_Harrison.jsonl)

```sh
ama agentclinic DATASET_DIR --toolbox --toolbox-cases 2 \
  --book-corpus BOOK_JSONL --config MODEL_CONFIG \
  --model dgx-qwen36 --simulator-model dgx-qwen36-agentclinic-sim \
  --moderator-model dgx-qwen36-agentclinic-judge --timeout 120 --out NEW_RUN_DIR
```

机制检查要求医生在不同回合完成问诊和检查，并在最后一个工具结果之后继续响应。Book 和 Web 组还要求检索结果进入后续医生请求。`--toolbox-autonomous-rag` 允许医生自主判断是否检索，该模式允许在一次都没检索的情况下完成。One-Shot 和 Reflection 共用通过判分的开发病例库，通过病例主诉选择相关例子。两组分别注入已解示例和反思策略。Notebook 在开发结束后冻结。所有评测病例的答案都由单独的 Moderator 判断。

`report.json` 分别记录工具动作、医生已读取的证据和最终诊断。`sequential_history_and_test` 标记分回合问诊和检查，`patient_and_measurement_evidence` 标记两类工具都返回了有效证据。`retrieved_evidence` 记录工具返回的检索来源 ID，`retrieval_seen` 标记检索结果已经进入后续医生请求。完整问答保存在 `messages.json`，可引用证据的释放事件保存在 `diagnostics.jsonl`。

### 历史轨迹复核

用新的轨迹检查器离线复核了两例公开 MedQA 的历史记录。基线和六个条件共 14 次运行，都完成了分回合问诊与检查，并取得了两类证据。两种 RAG 各有 2/2 次把检索结果送入后续医生请求。

| 条件 | 提交有效诊断 | 语义 Judge 判对 |
| --- | ---: | ---: |
| Baseline | 2/2 | 2/2 |
| Zero-Shot CoT | 1/2 | 0/2 |
| One-Shot CoT | 2/2 | 1/2 |
| Reflection CoT | 1/2 | 0/2 |
| Adaptive RAG（Book） | 1/2 | 1/2 |
| Adaptive RAG（Web） | 1/2 | 1/2 |
| Notebook | 2/2 | 2/2 |

两次格式无效、两次弃答均保留在分母。这个样本用于验证工具流程，估计工具收益需要更大的配对样本和自主检索设置。

## 核对报告和轨迹

1. 在 `report.json` 核对两组病例顺序、医生模型、模拟模型、Moderator 和请求预算。检查冻结笔记已出现在 Notebook 组的医生提示中，两组评测病例的标签仅由评分端读取。无诊断病例留在分母中，包括耗尽输出 token 预算且没有返回正文的病例。医生工具参数错误作为模型行为保留。模型连接、模拟器响应或裁判失败作为技术错误单列，受影响的一组不生成准确率。
2. 在 `comparison.trace_example` 找同一病例的两条轨迹，对照第一次不同的提问或检查请求，再看各自的返回内容和最终诊断。这个对照可以帮助定位行为差异，小样本和模型随机性限制了单条轨迹的归因。
3. 对照机制覆盖、诊断正确数和技术故障。Book 记录语料哈希和分片大小，Web 使用实时检索，查询与实际返回结果以归档为准。验证结果只描述所测病例和配置。
