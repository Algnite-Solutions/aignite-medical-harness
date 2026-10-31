# 统一评测环境：同一 PR 的七个阶段

更新日期：2026-10-31。阶段1–4已实施；阶段5执行、评分和报告基础设施已交付，但真实验收未全部通过。阶段6内部CI和阶段7共享环境CD尚未交付。各阶段继续累积在 PR #20，最终一起合并。历史审计保留原时间、配置和结果；当前真实成绩见[模型对齐进度](model-alignment-progress.zh-CN.md)。

| 阶段 | 已交付或计划范围 | 当前门槛与状态 |
|---|---|---|
| 1：准备审计与架构 | NAS权威存储，mini运行harness，Spark运行工具，模型服务独立；双镜像部署与数据权限边界、接口盘点 | 已交付。历史main/PR状态属于当时审计，不表示当前最新远端状态 |
| 2：注册、配置、数据预检 | `ama regression list/check`；注册与启用分离；统一NAS `sample/full`，分别锁定输入/评分身份；site-v2共享inference与任务覆盖 | 已交付。三个sample已准备；CDM使用经授权重建的固定cohort，不能称为原open100逐例复现；full缺失不得回退sample |
| 3：远端工具与初始化 | 版本化info/sessions/evidence/calls/delete协议、Python客户端、显式CDM SQLite初始化、病例会话隔离及清理 | 已交付。真实CDM工具服务在Spark候选端口18082完成模型调用验收；CXR/PathVQA当前固定协议无需远端工具，图像从NAS释放 |
| 4：双镜像与手动候选部署 | `ama-harness` / `ama-tools`，arm64/amd64；镜像不含数据、权重和密钥；NAS镜像包/清单SHA及image ID；Compose、隔离候选和挂载验证 | 已交付。历史[部署审计](container-deployment-audit.zh-CN.md)保留不变；没有切换共享环境或重建模型服务 |
| 5：回归、报告、真实手动验收 | 标准`ama run → ama eval`；有界病例并发及共享请求启动限速；固定sample/full、版本指纹、Decision v3 stage绑定、JSON/JUnit/摘要、失败和取消持久化 | 实现已交付，最新离线644 passed、1 skipped。DGX三个sample各100例均尝试并评分；CDM通过，CXR/PathVQA输出验收失败。SAGE已终态但两个任务受预算限制。full尚未完成真实全集运行，因此整体门槛未关闭 |
| 6：内部回归CI | 内部PR head、main实际提交与手动任务；默认DGX Qwen运行显式启用sample；手动选任务/sample/full；专用隔离runner、串行排队、脱敏结果与30天内网日志 | 尚未交付。需真实验证runner权限/网络/NAS、SHA关联、预算、取消、故障变红和报告回传。外部fork不运行内网任务；不使用pull_request_target执行PR代码；缺失或失败不得绿灯 |
| 7：验收驱动共享环境CD | 独立消费main对应候选验收结果，将精确匹配的工具镜像/协议/数据版本提升到共享环境，保留回退 | 尚未交付。仅实际main提交通过的完整验收可以提升；PR head通过不能直接提升；部署与切换须有独立动作和证据；本次收尾不自动部署 |

依赖顺序为阶段1 → 2 → 3 → 4 → 5 → 6 → 7。阶段5代码收尾和PR整理不等于三个任务都已通过，不能把输出失败基线交给CD作为放行凭据。阶段6可以先实现失败可见的回归流程，但真实验证完成前不能宣布CI就绪。

## 当前模型和运行范围

后续常规回归目标为DGX `dgx-qwen36`，请求现有Spark `10.214.105.106:8000/v1` 的 `qwen3.6` 基座。当前服务挂载标识为Qwen3.6-35B-A3B-FP8；别名/挂载标识不能替代权重字节级不可变身份。模型服务不由工具或harness CD重建、升级或切换。

配置显式启用MIMIC-CDM interactive、MIMIC-CXR findings、PathVQA，各100例，共300例。ROCOv2、Symptom2Disease及其他未启用任务不执行、不要求数据就绪、不计为通过。合并新benchmark不自动扩大运行范围。CXR/PathVQA沿用其现有单stage协议，不凭“interactive”名称新增观察或工具步骤。

site-v2初始共享配置为thinking=true、temperature=0、max_tokens=8192，无任务覆盖；DGX基线并发4、请求超时300秒，显式任务调用预算保持不变。配置解析、执行和报告共用resolver，普通`ama run`模型配置行为不变。详情见[配置与stage绑定](inference-and-stage-binding.zh-CN.md)。并发是独立病例worker，不是供应商异步Batch API。

2026-10-25提出的MedAI/DGX双模型600例矩阵属于历史计划，后续常规CI不自动执行该矩阵。MedAI与Discovery的CDM100新对比目前待执行/待报告，作为独立模型实验保留，不能预填成绩、替代DGX验收或改变默认启用配置。SAGE已完成的独立实验及预算未执行项保留在[结果页](model-alignment-progress.zh-CN.md)。

## 阶段5剩余gate

| 门槛 | 当前证据与剩余工作 |
|---|---|
| 三任务固定sample运行正确性 | DGX CDM100通过；CXR50例缺引用/摘要，PathVQA38例无JSON、8例截断。诊断不能补造字段或放宽验收，后续新实验必须独立记录完整失败 |
| 故障与完整报告 | 已修复输出截断/传输故障分类，以及发送前统一限速、取消和429等待队列边界；644项离线测试通过。仍需将真实服务故障注入、预算/取消证据与最终CI配置逐项核对，不能用单元测试代替实机验收 |
| full真实运行 | CXR findings-test-v1为2138例/3506图、PathVQA full为6719题，均有独立输入锁；尚未完成真实全集推理与评分。CDM full的范围/版本/锁仍须明确；不以sample充当full |
| 历史成绩比较 | 当前CDM固定重建cohort已就绪并完成真实工具调用；原open100仍未逐例定位，只限制历史对照，不再阻塞当前重建sample。不同模型/协议/inference指纹不声明严格可比 |
| CI与CD衔接 | 阶段6需要专用runner真实触发证据；阶段7只消费通过记录。工具、协议或依赖变化时必须先提供匹配的隔离候选，不能将代码合并视为服务已发布 |

候选准备使用阶段4部署入口，是独立可审计动作；具体自动触发与权限边界在阶段6/7实现时落实。本次只整理现有阶段5结果和PR，不发布新镜像、不切换共享工具环境。服务只能提供模型别名时，记录其局限，不声称完全可复现。
