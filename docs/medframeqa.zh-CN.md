# MedFrameQA 数据卡

本任务是英文单轮多图选择题，每个 question_id 对应一个 episode，turn 为 t1。
原题、选项顺序、image_1…5 的非空图片与编号关联全部保留。图片保留原始
JPEG/PNG/WebP 字节；不拼图、不截断、不重编码。answer 必须为大写选项标签。
公共 Decision v3 协议由运行时提供；任务 instructions 只补充多图选择题规则。

可用[三例真实数据 demo](../datasets/medframeqa_demo/README.md)体验 `ama chat`、`ama run` 和
`ama eval`。三题附带十张原始图像、固定来源和文件摘要。

来源是 SuhaoYu1020/MedFrameQA，数据卡声明 CC BY 4.0、仅 test、2,851 题、六个
Parquet 分片。三例 demo 依据发布方的许可声明提供，并附作者引用和来源。底层教学视频
版权尚未逐帧独立审查。完整真实快照、逐例预测、原始运行日志及私人配置保存在私有目录。

AutoMedBench medframeqa-task 默认从 test 按 seed=42 抽取 500 题并按原行序输出，
图片转 JPEG。它未固定 HF revision，所以历史 staged 的确切集合尚不能证明可重建。
AMA 只迁移问答任务，不迁移五阶段研究流程，也不复用宽松解析或论文模型分数。
完整官方来源链接、固定代码 revision、快照格式与从零复现命令见
[英文数据卡及操作手册](medframeqa.md)。真实快照已下载并校验；NAS 发布状态见下文。catalog 的标准 sample/full
尚未登记已发布 suite 的版本与执行配置，默认关闭真实回归。

数据流：原始 Parquet 与带 revision/摘要的 manifest → import 校验每条记录 →
AMA episodes/targets/私有 provenance → 显式 freeze 固定 suite → prepare 小型输入
投影与评分锁 → 标准 runner 按编号传全部图片 → Decision → 标准 eval scorer。
question_id 通过 SHA-256 形成稳定 episode ID；t1 和 frame_N 在各 episode 内唯一。
来源文件名、源图路径、视频/器官元数据、reasoning_chain 不进入模型输入。
正确答案仅在 targets；源 ID 对应关系仅在私有 provenance。

sample 按原 question_id 的 SHA-256 排序取前 100，不依赖文件行序或随机种子；
full 是所指定快照的全部 test 候选，不能未经验证声称官方 2,851 全量。
锁保存严格有序 ID、来源和所有相关文件摘要，prepare 只消费此锁。

score_medframeqa 接受 histories=，严格标签精确匹配。缺失、无效、冲突提交计零，
分母始终为预期 turn 数；答案有效率、准确率、严格协议合规率分别报告。
无效参考答案直接使评测失败。所有导入坏记录都终止整批并清理临时输出，
成功报告 n_skipped=0，不静默改变候选池。仍需人工审查图片内已有文字的内容风险。

共享目录已发布，但远端 AMA 运行时依赖和 prepare/check 环境验收仍需完成。


## 从零准备与统一入口

英文卡列出论文、HF、原始代码及 AutoMedBench staging 的固定链接与 revision。
从已有授权位置复用快照，否则先解析并保存完整 HF commit SHA，下载该版本的六个嵌入图片
Parquet 分片，逐一核对上游 LFS SHA-256。来源目录的 snapshot_manifest.json 必须列出
repository、resolved_revision 和每个文件的 path/sha256；这只是本地完整性记录，不独立证明来源。
导入允许部分快照用于开发，不能把部分快照称作官方全量。来源图片必须嵌入文件。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,research,medframeqa]'
export NAS_DATA_ROOT=/your/authorized/nas/root
export MEDFRAMEQA_RAW="$NAS_DATA_ROOT/source/medframeqa/REVISION"
export MEDFRAMEQA_AMA="$NAS_DATA_ROOT/converted/medframeqa/REVISION"
export PYTHON_BIN="$PWD/.venv/bin/python"
ama import medframeqa --source "$MEDFRAMEQA_RAW" --out "$MEDFRAMEQA_AMA"
bash scripts/run_medframeqa.sh freeze --source "$MEDFRAMEQA_AMA" --suite sample \
  --out "$NAS_DATA_ROOT/medframeqa-sample.lock.json"
ama regression prepare --benchmark medframeqa --suite sample \
  --source "$MEDFRAMEQA_AMA" --source-lock "$NAS_DATA_ROOT/medframeqa-sample.lock.json" \
  --nas-root "$NAS_DATA_ROOT"
ama regression check --config /your/site.json --execution-config /your/execution.json \
  --benchmark medframeqa --suite sample --nas-root "$NAS_DATA_ROOT"
```

full 单独使用 --suite full 冻结和准备，不把 sample 改名。准备目录按共同 layout 写入
inputs、evaluation、manifest.json 和最后的 prepared.json；引用原有图片与目标，不复制整批资源，
不创建 tools。旧目录不可覆盖。推理只访问公共输入和允许的图片，不能挂载原始来源、targets、
provenance 或评分锁。check 是准备/输入预检，run 才调用模型，eval 只给保存输出评分。

onboarding、results、batch 已合入 scripts/medframeqa.py；恢复保留在
scripts/medframeqa_recovery.py，由统一入口调用。旧三个模块入口已删除，shell 入口继续使用：

```sh
export EXPERIMENT_ROOT=/your/private/new-onboarding200
bash scripts/run_medframeqa.sh prepare --source "$MEDFRAMEQA_AMA" \
  --root "$EXPERIMENT_ROOT" --count 200
bash scripts/run_medframeqa.sh run --root "$EXPERIMENT_ROOT" \
  --config /your/private/models.json --env-file /your/private/model.env \
  --model YOUR_ALIAS --pilot
# 检查 pilot 后移除 --pilot，复用该次输出：
bash scripts/run_medframeqa.sh run --root "$EXPERIMENT_ROOT" \
  --config /your/private/models.json --env-file /your/private/model.env --model YOUR_ALIAS
# 仅在已授权时恢复无回复的传输失败：
bash scripts/run_medframeqa.sh recover --root "$EXPERIMENT_ROOT" \
  --config /your/private/models.json --env-file /your/private/model.env \
  --model YOUR_ALIAS --max-attempts 3
bash scripts/run_medframeqa.sh report --root "$EXPERIMENT_ROOT" \
  --out /your/private/new-results-snapshot.json
ama eval "$EXPERIMENT_ROOT/runs/YOUR_ALIAS/complete-summary/merged"
```

prepare 导出独立固定队列，同文件系统硬链接图片，因此需要硬链接能力。默认 200 题的
完整候选池、有序 ID、源摘要与来源写入 source_cohort/cohort；通用 prepare 把这个明确命名的
子集作为 local full，并不等于原始 full2851 或共同 sample100。实验目录应位于私有且 Git 忽略的位置。

当前 run/recover 在前台串行执行模型别名。Ctrl+C 保存原生 interrupted run 与 batch，
以 130 退出，不继续后续题目或模型；已被服务端接收的请求不能保证取消。中断/未知请求
必须先检查，不能自动重发。常规传输失败让 run 停止；显式 recover 使用独立保存的有限策略，
遵循 Retry-After，鉴权与配额错误停止。已返回的无效/incomplete 输出保持最终状态。

trusted_inputs 只从冻结源的公共文件重建 prepared 投影并校验输入锁、ID 顺序和图片摘要，
verify_runtime 再绑定实际运行字节；此过程不打开 targets/eval/provenance。
运行目录始终只含公共输入与图片。merge_batch 生成独立的标准 run，把 evaluator manifest
指向来源数据集，之后标准 eval 才读取参考答案。snapshot 从可信冻结源核对保存的实际消息。
联合修改 prepared/runtime/input-lock 不能绕过固定的 cohort/source 信任锚；这些锁是完整性
记录，不是抵御来源和信任锚全部被替换的数字签名。

新批次的代码身份覆盖统一脚本、恢复模块、两类 API transport、runner、recorder、schema 与 scorer。
旧锁与输出不回写；旧实验如需继续使用归档实现，新代码/配置使用新目录，旧结果仍可只读报告。
Responses 的 api=responses、max_output_tokens、service_tier=default/flex 是独立推理配置。

## 实测结果与分析

实际快照 `96083ae9405b2fdb687005c65902f2ee3d7c9f12` 的六个分片摘要均匹配上游，
2,851 个唯一 ID。5/6/7/8/9 选项的题目分别为 76/2724/48/2/1，有 43 个参考答案为 F。
AutoMedBench 的 A–E 配置不足以覆盖当前发布数据；AMA 保留全部选项，不截断或排除 F 题。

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
  不代表原始全量2851题，也不改变共同catalog的标准sample100的登记状态。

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

## 审计与老师要求

全部六组保存结果均核对同一冻结有序清单、每题一个 t1、实际初始消息、选项/图片顺序与图片摘要。
原 830 次尝试无孤立目录，没有重复保留已返回答案。独立标准 AMA eval 在新的评分投影上复核，
与原生 metrics 一致；原始锁、manifest、预测、消息及诊断不变。私有依据在 local_data/medframeqa：
final-audit、final-results-snapshot、pr-main-compatibility-snapshot、dgx-diagnostic-20261105、
supplement-20261110。逐题预测和原始日志不入 Git；附来源的三例真实 demo 与私有实验分开。

[论文 v2 Table2](https://arxiv.org/html/2505.16964v2) 报告 Qwen2.5-VL-72B-Instruct 42.65%、
GPT-4o 45.67%、MedGemma-27b-it 45.47%。模型、题集、生成预算及解析协议与 AMA 不同，
复现率为 N/A，不能用当前分数除以论文分数，也不能把差值单独归因于 AMA。

| 老师要求 | 当前判断 |
|---|---|
| 真实任务迁移与基线 | 已实现且审计，必须披露 Qwen 保留的一次 API 失败 |
| 同/相似模型复现 | 已给论文背景，但缺同模型同题的上游/AMA 对照，尚未完成复现验收 |
| 诊断相关性 | 含临床与影像推理，也有观察、定位、描述题 |
| 工具、多轮诊断相关性 | 较弱：一次给齐多帧后单选，没有病史询问、工具选择或行动反馈 |
| AMA 能力缺口归因 | 已观察到协议兼容性失败，尚未分离模型、模板、提示词和框架的影响 |
| 跳过病理 | 主体元数据为 CT/MRI/超声/X-ray，132 条 other 尚未逐题筛查，未事后更改冻结队列 |

完成的是任务级 200 题基线，复现与因果归因仍部分满足。MedFrameQA 适合作为辅助多图视觉回归，
优先级低于工具调用和多轮决策的诊断任务。不为贴合目标人为拆轮或添加工具。
后续应固定模型与题目，做上游协议/AMA 协议的配对对照；本次审查修复没有启动该实验，默认真实 CI 仍关闭。

## NAS 发布与离线验证

11 月 16 日转换后的 full2851 已发布到：
`/mnt/nas/data/processed/MedFrameQA/medframeqa-test2851-96083ae/`。
共享 sample100/full2851 在 `/mnt/nas/data/processed/ama-evaluation/medframeqa/{sample,full}/`；
独立 200 题在 `/mnt/nas/data/processed/MedFrameQA/onboarding200-v1/`。
9,179 个传输文件的远端 SHA-256 和相对资源绑定已核对。远端 AMA runtime 仍需 Python 依赖；
文件已发布不代表 catalog 启用或远端 run 成功。

```sh
RUN_API_TESTS=0 python -m pytest -q
python -m pytest -q tests/integration/test_dataset_contract.py -k medframeqa
```

离线测试覆盖不读答案的 preflight、prepared/runtime/锁的联合篡改、可信消息核对、子进程真实 SIGINT、
pilot 复用、恢复、标准 eval，以及 Responses 两种 tier 的断连/配额/incomplete 行为。
公共生命周期使用明确标注的合成 fixture；提交到仓库的三例 demo 均是真实来源数据。

11 月 19 日审查修复验证：**998 passed、11 skipped**，关闭真实 API 测试。
六组保存的 200 题 run 经标准 eval 复核全部指标一致，9,063 个原实验文件摘要未变。
新私有依据为原 onboarding 根目录的 review-20261119-snapshot.json 和
review-20261119-audit-v2/audit.json；本次修复未调用模型。
