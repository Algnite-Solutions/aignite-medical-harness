# MedXpertQA-MM 固定150题 AMA baseline

五个模型均完成固定150题的一次请求评测，安诊儿按用户要求停止。下表为标准eval的最终结果，所有失败均保留在150题分母。2026-11-18 用户明确授权六个候选模型并将规模改为150例；后明确停止安诊儿。没有native配对实验，因此AMA能力差距未建立，也不声称复现完整AutoMedBench或临床诊断能力。

## 固定范围与参数

HF revision `7e7c465a68eb2b866926bfa59c8c9d17a8daba65`，官方MM/test。选择`benchmarks/medxpertqa-mm/test150.lock.json`中的150个ID：按SHA256(UTF8("42:"+ID))升序、ID破同值，严格等于既有test200锁前150项。共233个图片引用，每题输入原题、所有选项及全部有序图片；参考答案和分类元数据仅供评分。

每题最多一次HTTP请求，max_calls=1，输出上限8192 token，超时180秒；没有工具、检索、自动重试或模型fallback。DeepSeek完成后，将其释放的Token Plan并发槽交给Qwen，使该套餐同时请求总数仍不超过2；仅继续未发送ID，输入与生成参数不变。Chat接口temperature=0，思考设置为提供商默认；GPT使用Responses API、reasoning=high、service_tier=default、store=false。这些是AMA工作流比较，思考实现及输入token计量不同，不能称为严格匹配的模型能力比较。

| 模型ID | 实际端点 | 状态 |
|---|---|---|
| Agents-A1 | discovery-api.intern-ai.org.cn/v1 | 已完成：74/150，49.33% |
| glm-5.3-flash | open.bigmodel.cn/api/coding/paas/v4 | 已完成：99/150，66.00%；保留早期3个按量端点失败 |
| qwen3.8-flash | token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1 | 已完成：104/150，69.33% |
| deepseek-v4.1-flash-1017 | 同上Token Plan | 已完成：89/150，59.33% |
| gpt-6.1-sol | api.openai.com/v1，Responses | 已完成：132/150，88.00% |
| AntAngelMed2.0-256k | medaimodel.medicalaibase.cn:30000/v1 | 首请求401；用户明确停止 |

API返回的model ID及fingerprint（若存在）保存在原始回复；实际权重和后端服务配置未获提供商证实，别名不能替代这些信息。

## 运行问题及保留原则

初始传输使用文件扩展名声明MIME，但队列中35张图片虽名为.jpeg，实际为PNG，Agents-A1拒绝其中一个请求。修正`wire_messages`按实际字节签名声明MIME后，仅继续日志证明从未发送的题目，图片字节及顺序不变。初始成功、失败、超时和中断时结果未知的请求都不重发。原运行目录不改写。

GLM最初按量端点报告余额不足；用户随后提供Coding Plan地址，合成图检查成功后，仅继续未发送的147题。此前失败保留在150题分母。安诊儿空body的400参数错误不能作为认证成功证据；实际带模型请求返回401，以实际请求为准并按用户要求停止。

所有组都按完整150题评分。分别报告内容准确率、有效答案率、AMA严格格式合规率和实际HTTP请求数。基础设施失败不能解释成模型医学能力不足。固定A基线为37/150（24.67%），有效答案与格式合规均150/150，外部请求0。

## 记录与复现

本轮私有原始记录位于工作区`local_data/medxpertqa-mm/real-test150-20261118/`（被Git忽略），包含protocol版本、无密钥models.json、运行器源码归档、HTTP原始回复、错误、usage及标准manifest/messages/decisions/metrics。请求记录保留文本及图像data URI摘要，图像字节由来源锁和cohort锁绑定，避免日志重复存储大量图片。凭据只在内存，不进入文件。

初始运行和继续运行不混写；最终合并时以原始发送日志定位题目，断言同一模型没有重复发送ID，再通过标准`ama eval`生成完整150题指标。每个合并结果保留source_runs和request-ledger，不重新调用模型。

从同一快照导入后，设置`benchmarks/medxpertqa-mm/experiment150.models.json`中相应的环境变量（只在本地提供密钥，不提交仓库），再使用标准入口：

```sh
# 假设已安装AMA，CONVERTED指向同一已校验导入，且已设置密钥环境变量。
CONFIG=benchmarks/medxpertqa-mm/experiment150.models.json
# MODEL_ALIAS可取 agents、glm、qwen、deepseek、sol。
python - "$CONVERTED" "$CONFIG" MODEL_ALIAS <<'PY'
import json, sys
from pathlib import Path
from ama.model import Model
from ama.runner import execute
ids = json.loads(Path('benchmarks/medxpertqa-mm/test150.lock.json').read_text())['episode_ids']
model = Model.from_config(sys.argv[3], Path(sys.argv[2]), timeout=180)
run = execute(Path(sys.argv[1]), model, episode_ids=ids, max_calls=1)
print(run)
PY
ama eval runs/RUN_ID
```

这是新实验的复现命令，不应自动重跑本轮已保存请求。模型响应格式错误及错误选项都不得通过重新生成“修复”。

## 最终结果与解释

| 模型 | 正确/150 | 内容准确率 | 有效答案率 | 包络及任务answer格式合规 | 仅AMA包络合规 |
|---|---:|---:|---:|---:|---:|
| gpt-6.1-sol | 132/150 | 88.00% | 100.00% | 100.00% | 100.00% |
| qwen3.8-flash | 104/150 | 69.33% | 92.00% | 91.33% | 92.00% |
| glm-5.3-flash | 99/150 | 66.00% | 81.33% | 19.33% | 74.00% |
| deepseek-v4.1-flash-1017 | 89/150 | 59.33% | 88.67% | 79.33% | 87.33% |
| Agents-A1 | 74/150 | 49.33% | 85.33% | 56.00% | 85.33% |
| 固定A（无真实推理） | 37/150 | 24.67% | 100% | 100% | 100% |

“有效答案”允许可恢复的合法裸字母用于内容评分；任务要求的answer必须是仅含choice字段的对象。第五列同时要求通用AMA包络严格合规和合法任务answer结构，第六列仅检查通用包络。不得混用这两个格式指标。

安诊儿仅发起1次请求并收到401，随后用户明确停止。完整分母下算术指标为0/150，但这是认证/停止状态，不是其医学能力证据，故不参与上表模型比较。

运行故障：Agents保留1次MIME拒绝；GLM保留3次按量通道余额不足及3次内容检查拒绝；DeepSeek保留4次内容检查拒绝；Qwen保留12次超时，结果及用量未知。提供商另报告Agents19次、GLM15次、DeepSeek13次输出达到长度上限；这与空答案/无效答案可重叠，不能相加当作独立失败人数。所有请求不重试，原始回答不修复。

观察：本队列中GPT的内容与格式指标均较高；GLM的内容分数与任务answer格式率差距很大。原始解析记录显示多次使用裸字母answer，另有包络不合规及截断。它们是可定位的工作流现象，不能从这些跨模型结果推断AMA相对native降低了多少医学能力。

比较范围：均为同一150题/233图，但模型权重、训练、后端及思考机制不同，且保留了基础设施失败。没有native配对，没有临床验证，也不是论文GPT-4o在完整MM test上的匹配复现；严格复现比率N/A。高选择题准确率不能直接证明完整诊断或多步自主科研能力。

复核证据：[汇总JSON](../benchmarks/medxpertqa-mm/experiment150.results.json)记录分子/分母、原始错误分类、输出长度状态、已知token用量、返回模型ID及指纹（如提供），并附逐模型输入审计。完整150题源身份复核通过；每个完成模型均为150个互不重复ID、233个完整且有序的原始图片字节引用。

NAS归档：`/mnt/nas/data/processed/MedXpertQA-MM/onboarding150-v1/experiment-final.tar.gz`。包含无密钥配置、锁、协议、源码归档、原始HTTP回复、标准run/eval记录及合并发送清单；不重复保存源图像。独立NAS评分重放已完成，同一NAS快照重新评分后的全部指标与原记录逐项相同，新增模型调用0。回执为同目录`evaluation-replay.json`，仓库副本见[重放回执](../benchmarks/medxpertqa-mm/experiment150.nas-replay.json)。

归档SHA-256（本地与NAS均核对一致）：`63d804fe93cadd5795b475b5187a4665dfb1067d9e6444df1d42c9e4ab269c1a`。归档约13.5 MB，运行记录已检查不含密钥，没有源图像副本。

完整源格式核查：2858张图片由2309张JPEG和549张PNG构成，其中388个文件的后缀与真实MIME不一致。固定150题涉及其中35张错后缀图片。现有NAS数据包字节和锁均未改变，按更新后的AMA客户端发送即可正确声明类型。

离线验证：完整测试972 passed、11 skipped；另在干净虚拟环境仅安装`.[medxpertqa-mm]`，真实demo通过标准run/eval，统一import CLI可用。原始回复、超时和拒绝没有重新生成；无密钥模型配置、结果汇总、数据锁、demo及必要代码变更均纳入本改动；原始运行记录在上述NAS归档中保留。
