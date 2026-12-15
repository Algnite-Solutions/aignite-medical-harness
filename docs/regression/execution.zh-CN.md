# 标准运行、并发与独立评分

更新：2026-10-30。已提供 `ama regression run` 编排和原生病例并发；真实医学验收结果以运行生成的报告为准，代码和离线测试通过不表示真实回归通过。
默认使用 DGX `dgx-qwen36` / `qwen3.6` 基座，仅启用 CDM OpenQA 和 CXR findings。

## 运行入口与并发

站点配置使用输入 / 评分独立范围和锁；另用[执行配置](../../benchmarks/regression.execution.example.json)指定可信发布清单、模型配置、harness源码目录及每个任务的显式预算。
`ama regression run` 和 `ama run` 的并发默认均为1；配置 `concurrency` 或传 `--concurrency` 可选择1–128个病例worker。
内网 DGX 配置使用并发 4；其他环境需按实测容量显式设置。

```sh
ama regression run --config /private/site.dgx-qwen36.json \
  --execution-config /private/execution.dgx-qwen36.json \
  --suite sample --concurrency 4 --output /private/regression/unique-sample-run

# 普通数据集运行也可直接使用同一并发能力。
ama run /dataset --model dgx-qwen36 --config /private/ama.json \
  --concurrency 4 --max-run-seconds 900 --runs-root /private/runs
```

这是客户端病例并发，不是供应商异步Batch API；没有声称已验证服务端continuous batching。
每个病例独立构造Model、Agent、RemoteClient、工具会话和Recorder；同一病例的turn和工具依赖仍使用原有顺序循环。
worker调用标准 `execute()`，不实现第二套模型循环；子记录全部保留并合并成标准run目录，仍由标准 `ama eval` 评分。
队列仅保持至多指定数量的在途病例；HTTP / 工具失败不自动重放，特别是不重试有副作用的会话或工具请求。

## 身份与容器边界

执行前验证受控release SHA、所选平台的两个发布包字节身份，以及本地harness镜像的实际image ID、平台、代码 / context / base / 依赖锁labels。
启动前查询模型清单，明确要求配置的请求ID存在，不使用第一个模型或适配器代替。模型配置只保留环境变量名，密钥不写入报告。
工具任务还要求私有候选manifest、客户端和真实info的release / image / code / schema / data身份一致；候选工具输入锁及源cohort锁必须与本任务相同。
CDM 候选工具注册须匹配 OpenQA 的 100 例输入锁。回归前置探针按登记定义逐一实际调用CDM五工具，并验证状态、内容结构与证据；imaging先在锁定cohort内寻找有报告的病例，再验证正向读取与未知report ID负向断言，全cohort无报告明确阻塞，不能删去未覆盖工具。探针会话与正式病例独立，不读取targets；当前未提供探针契约的其他工具任务明确unsupported。

探针总预算由`tool_probe_timeout_seconds`限定（默认60秒、上限600秒，且不超过任务run预算），每次请求按剩余时间收紧连接/请求超时，超时仅保留有界DELETE清理。实际call/session事件及失败类别在finally写入私有`tool-probe.json`；执行报告与CI脱敏产物保留固定覆盖断言、策略hash及调用/会话计数，promotion拒绝旧版无完整探针记录的验收。

harness 源码可通过显式只读 `src/` overlay在已核验的运行时镜像执行；每次固定源码全文件内容摘要、可获取的Git SHA及镜像原始代码SHA，并在结束后重核源码未变。
报告明确标记 `source_overlay=true`，不把未提交源码冒充镜像labels中的已提交代码；依赖仍来自被核验镜像。本轮保留原有镜像身份，未重建模型服务。
输入锁包含instructions、episode和图像摘要；评分锁独立绑定targets、eval及输入锁。对比指纹还包含scorer、模型请求配置、并发 / 调用限制和适用的候选身份。
仅有模型运行别名时明确标记 `alias_only`，不能宣称权重完全不可变。

推理容器使用UID10001、只读root、禁提权、能力清空、有界内存 / PID / tmpfs。
只挂dataset.json、episodes.jsonl、instructions.txt三个输入文件、显式NAS artifacts、选择的无密钥模型配置、源码和本次输出；不挂targets、eval、NAS根或Docker socket。
评分在推理结束后启动另一容器，关闭网络，不传模型和工具密钥。仅评分容器挂载 targets / eval。
CDM OpenQA 由受信任的运行进程读取已校验的目标投影，调用内网 `dgx-qwen36-judge`。
裁判与 `ama eval` 共用 [ama.json](../../ama.json) 中的非思考配置，温度为 0.7。
每次仅提交固定问题、主诊断参考、候选诊断和 `reasoning_summary`。
`diagnosis` rubric 以主诊断为评分对象，推理摘要只用于澄清诊断。证据核验留给 Grounding。
回复及逐次请求摘要只写入私有目录。评分容器按顺序核对请求摘要、重放回复并运行标准 Answer 评测。
摘要不符、缺少回复或未完成评分均使回归失败。`open_qa_score` 表示语义平均分。
回归比较会核对裁判配置和评分实现的摘要。更改 `grading_prompts.yaml` 会使旧基线失去可比性。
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
任务答案格式、医学准确率、CXR轻量指标和PathVQA指标另报，没有默认医学质量通过阈值；“执行通过”不表示临床质量合格。
仅统计显式启用的任务；已启用任务缺少前置条件时标记 blocked，整个 suite 为 incomplete 且 CLI 退出2。
`--baseline /private/previous/report.json`只在完整版本指纹相同的任务上标记可比较；不同scope、模型或代码不能冒充同一历史基线。

## Full与实际状态

sample / full必须使用各自独立输入及评分锁，full缺失不能回退sample。
full还要求配置 `sample_measurement` 指向同模型 / 源码 / release的sample报告、该任务sample通过且无模型错误，以及 `budgets.full.<task>.evidence=measured`。
full预算至少覆盖sample实测每例wall耗时按full数量放大后的1.5倍。不同任务单独估算；不能把合成吞吐直接当成真实full预算。

当前 DGX Qwen 的 sample 实测结果见[结果页](model-alignment-progress.zh-CN.md)。full 尚未完成真实全集运行，必须先取得适用的 sample 测量及独立预算。
