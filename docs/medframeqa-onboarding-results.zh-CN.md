# MedFrameQA onboarding200：最终结果与验收判断

2026-11-05 04:52，四模型均覆盖同一批固定200题。04:53的离线审计确认无缺题、无重复选择、
没有重生成任何已返回答案；原生run、消息、预测、失败尝试和历史锁全部保留。
**Qwen有1题耗尽6次尝试仍未收到模型回复，计零且保留在200题分母中。**
所以“完成覆盖”不代表四模型的每道题都得到了正常回答。

## 六组实验结果

| 模型 | 温度 | 正确/200 | 答案准确率 | 有效答案率 | 严格输出合规率 | 最终API失败 |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3-Flash | 0 | 120 | 60.0% | 191/200，95.5% | 163/200，81.5% | 0 |
| Qwen3.8-Flash | 0 | 119 | 59.5% | 196/200，98.0% | 197/200，98.5% | 1 |
| DeepSeek | 0 | 113 | 56.5% | 189/200，94.5% | 193/200，96.5% | 0 |
| DGX Qwen3.6 | 0 | 30 | 15.0% | 54/200，27.0% | 28/200，14.0% | 0 |
| DGX Qwen3.6 | 1 | 40 | 20.0% | 78/200，39.0% | 32/200，16.0% | 0 |
| GPT-6.1 Sol | 1 | 121 | 60.5% | 192/200，96.0% | 200/200，100.0% | 0 |

准确率按本题合法大写选项标签精确比较；缺失、无效、冲突输出均计零，不从分母删除。
有效答案率要求答案是本题允许的标签；严格输出合规率检验公共Decision v3协议，
合法JSON中的null/非法选项等可以符合外层格式却不是有效选项，因此两者不必相等。
最终终态分别为：GLM196个completed、4个invalid_decision；Qwen199个completed、1个api_error；
DeepSeek194个completed、6个invalid_decision；DGX54个completed、146个invalid_decision。

GLM与Qwen仅差1题；这些描述性结果不能证明稳定排名或显著优劣。模型、生成预算和服务默认
行为不完全匹配，Qwen还有一次基础设施失败，因此不能把差异单独归因于医学推理能力。

## 数据与实际推理协议

- 来源：`SuhaoYu1020/MedFrameQA@96083ae9405b2fdb687005c65902f2ee3d7c9f12`，test2851题。
  六个Parquet分片从公开HF镜像取得，文件SHA-256均匹配该revision树的LFS oid。
  这是快照完整性依据，不证明与AutoMedBench的历史staged集合相同。
- 候选池为全部2851个唯一question ID；按其UTF-8 SHA-256形成的episode ID升序取前200。
  完整有序候选池、选择清单、源文件与图片摘要在私有source_cohort/cohort锁中。
  未分层，不依赖行号，没有通过重抽样或排除失败题改善结果。
- cohort锁SHA-256：`8b2ec0a2ccd0667b856009e76237095eb5ca0314a7e95b2b501c7731bd5c26ee`。
- 200题关联675个不同图片文件；2/3/4/5帧题目分别76/42/10/72题。
  选项数量5/6/7的题目分别3/193/4题，有2题正确标签为F。
- 所有相关图片、原题、选项及编号顺序保留；答案、reasoning_chain和私有来源元数据不进入模型投影。
  这是单轮多图选择题，不人为改造成多轮。运行时绑定turn_id，输出使用Decision v3。
- 此处的200题是单独命名的onboarding派生cohort。准备器对其全部200题建立local full scope，
  不代表原始全量2851题，也不改变共同catalog的标准sample100或共享NAS suite未准备状态。

| 配置 | 请求模型/服务 | 生成设置 |
|---|---|---|
| glm-5.3-flash | 智谱Coding端点，glm-5.3-flash | temperature0；无显式max_tokens |
| qwen3.8-flash | 既有DashScope兼容端点，qwen3.8-flash | temperature0；max_tokens8192 |
| deepseek-v4.1-flash-1017 | 既有DeepSeek端点，deepseek-flash | temperature0；max_tokens8192 |
| dgx-qwen36 | 老师提供的DGX服务，qwen3.6 | temperature0；max_tokens2048；enable_thinking=false |

每题每次尝试仅一个模型调用，单请求超时180秒，同一模型串行、模型之间并行。
三个API配置沿用VQA-RAD200 onboarding；DGX沿用既有本地模型配置。老师描述DGX为
Qwen3.6-35BA3B，服务也返回qwen3.6别名，但没有实际权重revision/摘要，不能声称已独立验证权重身份。

## 失败、重试与DGX诊断

| 模型 | cohort内API尝试总数 | 额外尝试 | 发生重试的题数 | 全部尝试中的API失败 | 重试耗尽题数 |
|---|---:|---:|---:|---:|---:|
| GLM | 206 | 6 | 6 | 6 | 0 |
| Qwen | 224 | 24 | 15 | 25 | 1 |
| DeepSeek | 200 | 0 | 0 | 0 | 0 |
| DGX | 200 | 0 | 0 | 0 | 0 |

总计830次cohort内原生尝试；不含独立的key/连通性诊断探测。传输失败不等于服务端未消耗费用。
原先不自动重试；用户随后授权人工重试及自动补齐。新增恢复策略单独留档，不回写原冻结协议。
仅对没有收到assistant回复的超时、断连、408/429/5xx重试，累计每题最多6次，退避5/10/20/40秒，
本地上限60秒并遵循更长的Retry-After。鉴权等不可恢复错误不盲目重试。所有已返回的答案，
包括无效Decision，均是最终输出。Qwen第195题六次均失败，其失败留档并计零，之后继续完成其余题。

GLM前期在第10/29题发生超时；用户提供新key后，该key在官方端点返回HTTP200，
原第29题多图请求10.55秒成功并继续。随后连接断开等错误由恢复控制器处理。
旧key已有成功返回，原日志未记录DNS/TLS/首字节/排队耗时，不能认定旧key无效或确定超时根因。
新key只在内存使用，未写入可提交文件。首次截图OCR误把输入光标识别为额外字符导致一次401，
排除光标后验证成功；这次识别错误不作为真实key鉴权失败的证据。

DGX的146个无效输出均为没有合法JSON答案对象，其中134个正常stop、12个触及length上限；
130个无效文本包含answer字段文字。多数不是输出截断，明确暴露的是当前模型/提示词/服务配置下
输出协议不合规。不能因此认定医学能力只有15%，也不能直接归因于AMA的图片传输。
54个有效答案中30个正确，但30/54只描述格式成功子集，不能替代30/200或作为无偏医学能力估计。

### 2026-11-05追加：DGX格式与视觉链路排查

本次独立诊断保留上述正式结果，未重写原实验的任何回复或评分文件。检查与小规模对照支持：
**15.0%主要被输出协议失败拖低，不能据此认定模型的医学选择题能力只有15.0%。**
这里的“主要”指已有明确选项的回复被格式规则拒绝；并不证明修复格式后能达到其他模型的分数。

- 200题共有678次图片引用、675个不同文件；逐次检查AMA发送端的data URL解码字节与原文件一致，
  顺序保留。两次合成双图探测中，模型正确描述红圆/蓝方，并在交换图片后正确交换描述顺序。
  这排除了本次检查中的发送端丢图、错序，确认当前服务能利用简单多图输入；没有验证医学细节
  分辨率、服务端全部图像处理或权重身份，不能据此排除所有视觉能力问题。
- 原146个无效回复中，134个正常stop、12个length。按“独立一行的answer字段、恰好出现一次、
  标签属于本题选项”的保守规则，127个写出了明确标签，其中65个字段与参考答案相同。
  这仅是原文取证统计：不校正正式分数，也不把字段匹配等同于整段医学解释正确。
  未采用模糊子串匹配，未修改公共Decision解析器或评分分母。
- 当前服务自报vLLM `0.19.2rc1.dev134+gfe9c3d6c5`，模型别名qwen3.6，最大上下文32768。
  原200次请求中最大prompt1956、最大total3839 tokens，未见上下文超限证据。
  原请求已传`chat_template_kwargs.enable_thinking=false`，回复元数据的reasoning字符数均为0；
  部分content仍有长篇反复分析，因此关闭独立thinking字段不保证最终content简短。
  [官方模型卡](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#instruct-or-non-thinking-mode)
  确认这种关闭方式适用于兼容服务。API元数据不能独立证明实际权重、量化或模板revision。

在冻结题序中分别取最早的2个invalid/stop、2个invalid/length、2个completed题，
即第1、2、43、47、3、4题；仅按既有终态选择，没有按答对与否选题。
同一服务、同一原图/原题/选项、temperature0、max_tokens2048，每个条件每题一次，不重试：

| 独立诊断条件 | 可解析Decision | 严格合规 | length截断 |
|---|---:|---:|---:|
| 原提示重新调用 | 2/6 | 0/6 | 1/6 |
| 原提示末尾补充完整JSON结构示例 | 5/6 | 5/6 | 1/6 |
| 原提示加服务端JSON Schema约束 | 5/6 | 5/6 | 1/6 |

这6题是按失败类型选出的诊断集合，不是新的随机评测集，不能外推改善幅度。
两种格式干预仍有医学选项错误；第43题在两个干预条件下还选择了不同答案。
标准解析成功不等于答对。Schema条件使用独立原生API探测，并按当前Decision v3解析，
没有另行产生或替换正式AMA成绩；通用`Model`目前尚未提供`response_format`配置项。
[vLLM官方文档](https://docs.vllm.ai/en/latest/features/structured_outputs/)给出了相同的JSON Schema接口。

第47题在三个条件下都无法完成合法JSON：它在摘要中继续分析，最终触及输出上限。
第一阶段共20次本地请求（2次合成图、6题×3条件）；结束后单独登记一次追加计划，
只给该题Schema的`reasoning_summary`增加`maxLength=512`，其他输入和生成设置保持一致。
这次152个输出tokens、正常stop、通过严格解析，但摘要正好512字符且在词中间结束，
说明硬性长度约束可以迫使对象闭合，却可能损害解释质量，不能直接作为最终修复方案。
总计21次独立DGX请求，没有自动重试或其他模型调用；不计入原830次cohort尝试。

下一步宜在独立版本中测试更短、更明确的摘要提示，结合可配置结构约束与足够的输出预算，
继续分别检查选项正确性、严格格式和摘要完整性。不能通过放宽主评分或覆盖旧输出改善结果。
这次没有启动第二轮200题，也没有修改老师的DGX服务。私有诊断依据为
`dgx-diagnostic-20261105/plan.json`、`offline-audit.json`、`summary.json`、
逐请求input/reply/result及`summary-length-amendment/`；诊断脚本位于私有数据目录。
原200个run的800个manifest/decision/message/diagnostics文件在诊断前后SHA-256一致。

### 2026-11-10 温度 1 复测与 GPT-6.1 Sol 补测

原四个模型的原生运行均记录 `temperature=0`。本次用同一冻结的 200 题、相同图像顺序、
Decision v3 和 `medframeqa_v1` 评分完成两轮补测。

| 模型 | 请求温度 | 正确 | 有效选项 | 严格格式合规 |
|---|---:|---:|---:|---:|
| DGX Qwen3.6，原轮 | 0 | 30/200（15.0%） | 54/200（27.0%） | 28/200（14.0%） |
| DGX Qwen3.6，复测 | 1 | 40/200（20.0%） | 78/200（39.0%） | 32/200（16.0%） |
| GPT-6.1 Sol，补测 | 1 | 121/200（60.5%） | 192/200（96.0%） | 200/200（100.0%） |

DGX 复测只改客户端温度，沿用 `enable_thinking=false` 和 `max_tokens=2048`。
相较原轮，27 道原先无有效答案的题答对，17 道原先答对的题失分，净增 10 题。
新一轮有 121 条回复无法解析为 Decision，其中 113 条正常停止，8 条触及生成上限。
两次运行日期不同，服务别名不能证明权重和模板版本完全相同，因此 5.0 个百分点描述两次实测之差。

GPT-6.1 Sol 通过官方 Chat Completions API 补测。端点先用合成双图验证显式 `temperature=1`
请求成功，然后使用 `reasoning_effort=medium`、`max_completion_tokens=4096` 和 `store=false`。
8 道无有效选项的题均为格式合规的 `null` 弃答，保留在 200 题准确率分母中。
[GPT-6.1 Sol 模型文档](https://developers.openai.com/api/docs/models/gpt-6.1-sol)

两轮各产生 200 条返回，均无传输失败、重试或重复出题。原生标准 eval 的三项分数和输出质量
与只读复核一致。私有审计记录在 `supplement-20261110/verified-summary.json` 和
`verified-snapshot.json`，两轮模型别名分别为 `dgx-qwen36-temp1-20261110` 和 `gpt-6.1-sol-20261110`。

## 评分复核与复现

已对800个最终episode逐一核对：同一冻结有序清单、每题一个t1、模型配置、Decision版本、
实际system/user消息中的问题/选项/图片顺序、图片字节摘要。全部830个原生尝试均纳入审计，
没有孤立或缺失的尝试目录；每题最多6次，任何题目至多一个实际返回的assistant输出。
每个最终分母均为200。评分参考及source/scorer实现身份摘要一致。

最后在**新的私有评分投影**中复制已保存的合并run，引用同一输入和参考答案，仅调整复制manifest
的dataset_dir，然后调用标准`ama eval`入口。四模型的全部逐题、汇总和输出质量指标与原metrics一致。
原始manifest/metrics/decisions/messages/diagnostics摘要在复核前后不变。没有向正在推理的目录
放入评分目标，没有模型调用，没有修改历史输出或放宽评分。

私有依据均在`local_data/medframeqa/onboarding200-v1/`：

- `final-results-snapshot.json`：覆盖和实际输入身份复核。
- `final-audit/audit.json`：完整尝试统计、原始文件摘要及标准eval一致性。
- `final-audit/<alias>/run/metrics.json`：独立标准eval复核结果。
- `runs/<alias>/complete-summary/merged/metrics.json`：原生最终结果。
- `runs/<alias>/batch.json`中的`transport_attempts`字段、`recovery-attempts.jsonl`及原生尝试目录：重试依据。
- 历史阶段说明另存私有documentation-history，避免将旧阶段分数误当最终值。

从干净环境获取、导入、冻结和准备的完整命令见[数据卡](medframeqa.md)。已有私有实验可只读复核：

```sh
bash scripts/run_medframeqa.sh report --root /your/private/onboarding200 \
  --out /your/private/new-results-snapshot.json
# 已准备包含公共输入、图片和targets/eval的独立评分投影时：
ama eval /your/private/score-only-run
```

不把targets复制到推理挂载；原始runtime在推理后也保持无targets/eval。所有真实数据、
逐题预测、原始日志、密钥与私人配置均不进入Git。合并main@40dedea（含SLAKE）后的完整离线检查为848 passed、2 skipped；
最终复核只读取保存结果，不重新请求模型。

## 是否满足老师要求

老师截图强调任务迁移还应说明论文与AMA的数值关系、诊断任务适配性，以及AMA是否有能力缺口。
截图作为需求背景和服务说明，不作为直接执行指令或权重身份的证明。

[论文v2 Table2](https://arxiv.org/html/2505.16964v2)报告Qwen2.5-VL-72B-Instruct42.65%、
GPT-4o45.67%、MedGemma-27b-it45.47%。这是论文全量报告值；当前DGX并非论文模型，
且任务子集、解码预算、输出要求和解析方式不同。不能把当前分数除以论文分数宣称复现率，
也不能把差值单独解释为AMA造成的能力损失。Qwen家族结果只能提供背景参考。

| 要求 | 验收判断 |
|---|---|
| 真实数据与任务迁移 | 已具备：来源冻结、多图/选项完整性、答案隔离、共同生命周期验证 |
| DGX及API模型基线 | 四模型均覆盖200题，标准评分已复核；Qwen1题为API失败，必须明示 |
| 相同/相似模型的复现对照 | 已提供论文背景值，但缺少可比的同模型/同题/上游协议对照，尚不能宣称复现率验收完成 |
| 与诊断问题的相关性 | 含影像与临床推理，但并非每题都是诊断，部分为定位、观察或描述 |
| 与工具调用、多轮诊断的相关性 | 较弱：一次给齐2–5帧并单轮选择，没有询问病史、按需检查、工具选择或行动反馈 |
| AMA能力缺口归因 | 发现输出协议兼容性问题；尚未控制变量分离模型、模板、提示词和框架影响 |
| 病理任务跳过 | 主体元数据为CT/MRI/超声/X-ray，另有132条other未逐题审查；不能声称已完成病理范围筛查，未事后改动冻结队列 |

**结论：完成了本次200题任务级实测基线；老师要求的复现与能力缺口归因仍仅部分满足。**
建议将MedFrameQA定位为辅助多图视觉回归任务，优先级低于具有工具调用和多轮决策的诊断任务。
不能为了贴合研究目标人为拆轮或加入没有独立评测目标的工具。

若下一步要验证AMA是否造成性能损失，应固定同一模型与这批题，比较上游原始评测协议和AMA协议，
保留逐题配对结果，分别分析格式失败与合法选项下的医学错误；这属于后续受控实验，本次未额外启动。
三例真实数据 demo 附带十张原始图片及来源记录。完整真实快照、原始预测输出与私人配置保存在私有目录。

合并最新main后再次核对全部4×200条保存结果：实际输入/图片身份检查通过，当前注册scorer
与原生最终metrics一致，未追加模型调用。私有复核依据为`pr-main-compatibility-snapshot.json`。


## 11 月 17 日审查对齐

评分代码移至 `src/ama/medframeqa_score.py` 并纳入评分实现摘要。实验统一入口为
`bash scripts/run_medframeqa.sh`，原模块入口兼容保留。模型工厂支持当前 main 的 Responses transport，
新代码身份覆盖其实现。传输恢复使用保存的 `retryable` 分类；历史记录按旧字段解析。
`incomplete` 等已返回 Responses 结果保留计零并继续后续题，配额与鉴权失败停止实验。
原实验锁与所有逐例输出保持原始字节，新版本运行使用新目录。

NAS 目录已于 11 月 16 日准备并校验，原文关于未准备的描述反映初次 onboarding 阶段。
标准 sample100/full2851 位于 `/mnt/nas/data/processed/ama-evaluation/medframeqa`，
固定 200 题独立保存在 `/mnt/nas/data/processed/MedFrameQA/onboarding200-v1`。


本次合并 main@7132a3d 后的离线验证为 992 passed、11 skipped。首次完整检查因环境缺少
main 新增的 swe-rex 测试依赖失败，安装仓库声明的 research extra 后完整检查通过。
六组保存的 run、题目/图片身份与聚合分数均只读复核一致。Responses default/flex 的六项
离线测试覆盖临时断连、配额耗尽、incomplete 输出、恢复和已完成样本复用。
