# 阶段5：标准运行、并发与独立评分

更新：2026-10-30。已提供 `ama regression run` 编排和原生病例并发；真实医学验收结果以运行生成的报告为准，代码和离线测试通过不表示真实回归通过。
本轮按用户选择只运行 DGX `dgx-qwen36` / `qwen3.6` 基座，保留另一模型的配置和原双模型矩阵。此次单模型结果不能替代双模型验收。

## 运行入口与并发

站点配置继续使用阶段2的输入 / 评分独立范围和锁；另用[执行配置](../../benchmarks/regression.execution.example.json)指定可信发布清单、模型配置、harness源码目录及每个任务的显式预算。
`ama regression run` 和 `ama run` 的并发默认均为1；配置 `concurrency` 或传 `--concurrency` 可选择1–128个病例worker。
此次DGX从16开始，依据私有合成吞吐测试；该数值只是起点，不能视作已验证的临床吞吐或所有服务的默认设置。

```sh
ama regression run --config /private/site.dgx-qwen36.json \
  --execution-config /private/execution.dgx-qwen36.json \
  --suite sample --concurrency 16 --output /private/regression/unique-sample-run

# 普通数据集运行也可直接使用同一并发能力。
ama run /dataset --model dgx-qwen36 --config /private/ama.json \
  --concurrency 16 --max-run-seconds 900 --runs-root /private/runs
```

这是客户端病例并发，不是供应商异步Batch API；没有声称已验证服务端continuous batching。
每个病例独立构造Model、Agent、RemoteClient、工具会话和Recorder；同一病例的turn和工具依赖仍使用原有顺序循环。
worker调用标准 `execute()`，不实现第二套模型循环；子记录全部保留并合并成标准run目录，仍由标准 `ama eval` 评分。
队列仅保持至多指定数量的在途病例；HTTP / 工具失败不自动重放，特别是不重试有副作用的会话或工具请求。

## 身份与容器边界

执行前验证受控release SHA、所选平台的两个发布包字节身份，以及本地harness镜像的实际image ID、平台、代码 / context / base / 依赖锁labels。
启动前查询模型清单，明确要求配置的请求ID存在，不使用第一个模型或适配器代替。模型配置只保留环境变量名，密钥不写入报告。
工具任务还要求私有候选manifest、客户端和真实info的release / image / code / schema / data身份一致；候选工具输入锁及源cohort锁必须与本任务相同。
因此合成CDM候选不能作为原open100的候选。回归前置探针按登记定义逐一实际调用CDM五工具，并验证状态、内容结构与证据；imaging先在锁定cohort内寻找有报告的病例，再验证正向读取与未知report ID负向断言，全cohort无报告明确阻塞，不能删去未覆盖工具。探针会话与正式病例独立，不读取targets；当前未提供探针契约的其他工具任务明确unsupported。

探针总预算由`tool_probe_timeout_seconds`限定（默认60秒、上限600秒，且不超过任务run预算），每次请求按剩余时间收紧连接/请求超时，超时仅保留有界DELETE清理。实际call/session事件及失败类别在finally写入私有`tool-probe.json`；执行报告与CI脱敏产物保留固定覆盖断言、策略hash及调用/会话计数，promotion拒绝旧版无完整探针记录的验收。

阶段5的harness源码可通过显式只读 `src/` overlay在已核验的阶段4运行时镜像执行；每次固定源码全文件内容摘要、可获取的Git SHA及镜像原始代码SHA，并在结束后重核源码未变。
报告明确标记 `source_overlay=true`，不把未提交源码冒充镜像labels中的已提交代码；依赖仍来自被核验镜像。本轮保留原有镜像身份，未重建模型服务。
输入锁包含instructions、episode和图像摘要；评分锁独立绑定targets、eval及输入锁。对比指纹还包含scorer、模型请求配置、并发 / 调用限制和适用的候选身份。
仅有模型运行别名时明确标记 `alias_only`，不能宣称权重完全不可变。

推理容器使用UID10001、只读root、禁提权、能力清空、有界内存 / PID / tmpfs。
只挂dataset.json、episodes.jsonl、instructions.txt三个输入文件、显式NAS artifacts、选择的无密钥模型配置、源码和本次输出；不挂targets、eval、NAS根或Docker socket。
评分在推理结束后启动另一容器，关闭网络且不传模型 / 工具密钥；仅该容器增加targets / eval单文件挂载。
源targets可包含整个来源的多个split；此时在推理结束后显式投影本scope的答案，按原cohort顺序核验 `selected_targets_sha256`，只给评分容器挂这份投影。源NAS不变，答案不复制进推理挂载。
输出目录必须不存在；每次生成唯一run / 子run，原始文本、病例标识、错误详情与模型清单仅保留在私有记录中。

## 预算、取消与报告

每个scope必须显式配置每turn最大模型调用数、单请求超时和整个任务wall预算。
所有模型调用，包括工具之后的追加请求、错误和中断请求，都保留diagnostics并计数；调用预算不只计算最终回复。
共享deadline在每次模型请求前检查，停止启动新病例，缩短剩余HTTP超时；Ctrl-C经SIGINT到标准runner，等待有界在途请求完成finally和DELETE清理。
未执行turn持久化为 `not_executed`，失败病例不从分母删除。容器外超时会发SIGINT，超出清理窗口才停止该次拥有的容器。
尚无价格元数据时拒绝配置美元预算，避免宣称执行了无法核算的费用上限。

输出包含三个脱敏文件：

- `report.json`：固定sample每任务100的预期分母、完整性 / 输出 / 清理检查、调用数、usage、HTTP429、实际耗时和吞吐、版本指纹与独立医学分数。
- `junit.xml`：每个启用任务一个测试项；blocked、failed、cancelled都计失败，不用skip形成绿灯。
- `summary.md`：任务聚合状态、分母、耗时、调用数和医学指标。私有数据不进入这些摘要。

通过要求cohort / turn完整且无重复、环境执行与评分成功、每个Decision可解析且结构有效、引用合法（含原规则的合法abstention）、要求的摘要存在及工具清理成功。
严格JSON比例和已有解析器修复的包装格式另计，不作为失败门槛；未释放 / 伪造 / 真正缺失的引用、不可解析Decision仍会失败。
任务答案格式、医学准确率、CXR轻量指标和PathVQA指标另报，没有默认医学质量通过阈值；“执行通过”不表示临床质量合格。此处纠正了首次严格格式硬门槛，证据见[原要求复核](execution-reassessment.zh-CN.md)。
只运行两个就绪任务时仍保留第三个任务为blocked，整个suite为incomplete且CLI退出2。
`--baseline /private/previous/report.json`只在完整版本指纹相同的任务上标记可比较；不同scope、模型或代码不能冒充同一历史基线。

## Full与实际状态

sample / full必须使用各自独立输入及评分锁，full缺失不能回退sample。
full还要求配置 `sample_measurement` 指向同模型 / 源码 / release的sample报告、该任务sample通过且无模型错误，以及 `budgets.full.<task>.evidence=measured`。
full预算至少覆盖sample实测每例wall耗时按full数量放大后的1.5倍。不同任务单独估算；不能把合成吞吐直接当成真实full预算。

2026-10-30已恢复新的隔离工具候选并核验受控release与镜像，CDM登记仍为合成；NAS真实interactive和full-info两个源视图均有2,400条病例、cases与targets。脚本已明确open-v1、四组各25、seed42、interactive协议；当前未恢复的是历史cohort / run身份产物，CDM full也仍需独立范围和锁，不能称为CDM源数据不存在或sample协议未定义。
CXR findings100-v1和PathVQA pr100输入锁及NAS图像已验证。首次真实模型启动被自动审批拦截，随后用户明确批准将这两个固定sample的输入图像和问题发送至内网DGX Qwen3.6；最终两任务各100次调用、API错误0。依原要求复核后CXR通过，PathVQA仍有1条真实引用违规；整体incomplete，见[复核审计](execution-reassessment.zh-CN.md)。
首轮两任务各完成100次真实推理且无API错误；CXR严格JSON合规率19%，PathVQA因源targets包含未选择split而评分失败，原失败记录保留。该次运行的真实问题推动了评分投影修复，不改变源数据或放宽输出检查。
另一次显式SIGINT实验保留100个预期turn、52个已完成及48个未执行，记录52次调用，清理后该实验容器0；修复取消前未清除上一调用usage的边界情况后，再以新目录执行最终sample。
full输入已分别核验为CXR 2,138例 / 3,506图、PathVQA 6,719题；没有将sample授权自动扩展为full图像传输，尚无被接受sample支持的full执行预算。此时不能报告三个任务或full通过；未启用阶段6 CI或阶段7共享提升。

## Discovery独立模型评测

用户另明确批准相同固定sample输入发送至Discovery外部服务；使用既有别名 `discovery-deepseek-v4.1-flash-1017`，并发严格为1，不替换为MedAI / 官方模型，不删图。
输入 / 评分锁和任务自然交互保持一致；PathVQA按原binary / open子集报告，不人为创建CXR切片。各模型使用独立目录和指纹，跨模型成绩并列不是同模型历史回归比较。
首次HTTP429停止新病例调度，保留所有预期turn与未执行原因，不重试；同一provider的剩余任务明确阻塞。传输不完整的临床分数标记为不能用于完整子集性能比较，不把429当医学能力错误。

## 明确选择的串行恢复实验

默认行为仍是首次429停止新调度。用户明确要求继续完成实验时，可在执行配置中选择 `recovery`，仅支持并发1；它复用标准 `execute`／Agent循环，每次恢复创建全新病例／工具会话，不在HTTP层或工具调用内部重试。所有child attempts、失败事件和最终选择记录均保留。

```json
{
  "recovery": {
    "request_interval_seconds": 120.0,
    "max_episode_attempts": 4,
    "cooldown_seconds": 60.0,
    "max_cooldown_seconds": 900.0,
    "max_rate_limit_recoveries": 4
  },
  "resume_runs": {}
}
```

这些是本次Discovery明确选择的实验参数，不是声称provider公布的配额。间隔约束每次模型请求的起始时间，包含工具后续请求；HTTP429优先遵守 `Retry-After`，没有该header时按观察到的连续429指数冷却。恢复次数、单病例尝试数、单请求超时和总wall budget都有上限，不能无限循环；恢复额度耗尽后保留未执行病例，再对后续任务进行独立有界测试。

`ama regression run` 将策略以只读文件传入infer容器，标准入口也可显式使用 `ama run ... --concurrency 1 --max-run-seconds SECONDS --recovery-config POLICY.json`。`--resume-run PRIOR_RUN` 只导入严格匹配cohort／模型配置／源码／工具身份／策略的已完成病例，不发送它们；执行配置的 `resume_runs` 按benchmark列出对应私有run目录并只读挂载。不同2048／8192输出配置或不同策略的结果不静默混合。
本地工具身份绑定entrypoint路径、实际源码及静态本地import依赖；同路径改字节、切换工具文件或依赖变化均拒绝导入旧结果。恢复锁同时检查已加载模块，源码变化后须新进程加载，不能用新文件hash标记内存里的旧实现。无法锁定的用户动态import明确拒绝恢复，普通run的动态工具和多病例执行仍可使用。

重试仅针对操作或模型响应故障，例如HTTP429／连接超时／最终文本缺失；格式已被现有解析器修复、不可解析Decision或医学错误不会触发自动重试。工具或清理失败不允许自动新会话恢复。最终标准 `ama eval` 可以报告完整的eventual完成分数；JSON同时保留原始失败、首次完成数、恢复数及 `eventual_clinical_scores_valid_for_comparison`，不能把恢复后成功写成首次请求无故障。

响应诊断只追加 `finish_reason`、文本是否存在、reasoning字符数、工具调用数及token usage；公开报告不包含reasoning内容。前两轮Discovery的缺少最终文本响应均为2048个completion token全部用于reasoning；新的8192输出预算使用独立模型配置指纹，未覆盖共享 `ama.json`。

恢复模式下Agent的model-call duration包含请求前的pacing等待，属于端到端调用槽耗时，不解释为provider纯服务延迟；运行wall time／吞吐仍是完整实际耗时。所有尝试和历史失败均保留。
