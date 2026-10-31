# 统一评测环境：同一 PR 的七个阶段

更新日期：2026-10-31。阶段1–4已实施；阶段5执行、评分和报告基础设施已交付，但真实验收未全部通过。阶段6内部CI和阶段7共享环境CD已实现，正在完成实际运维配置与安装验证；自动事件链和共享环境提升尚未验收。各阶段继续累积在 PR #20，最终一起合并。历史审计保留原时间、配置和结果；当前真实成绩见[模型对齐进度](model-alignment-progress.zh-CN.md)。

| 阶段 | 已交付或计划范围 | 当前门槛与状态 |
|---|---|---|
| 1：准备审计与架构 | NAS权威存储，mini运行harness，Spark运行工具，模型服务独立；双镜像部署与数据权限边界、接口盘点 | 已交付。历史main/PR状态属于当时审计，不表示当前最新远端状态 |
| 2：注册、配置、数据预检 | `ama regression list/check`；注册与启用分离；统一NAS `sample/full`，分别锁定输入/评分身份；site-v2共享inference与任务覆盖 | 已交付。三个sample已准备；CDM使用经授权重建的固定cohort，不能称为原open100逐例复现；full缺失不得回退sample |
| 3：远端工具与初始化 | 版本化info/sessions/evidence/calls/delete协议、Python客户端、显式CDM SQLite初始化、病例会话隔离及清理 | 已交付。真实CDM工具服务在Spark候选端口18082完成模型调用验收；CXR/PathVQA当前固定协议无需远端工具，图像从NAS释放 |
| 4：双镜像与手动候选部署 | `ama-harness` / `ama-tools`，arm64/amd64；镜像不含数据、权重和密钥；NAS镜像包/清单SHA及image ID；Compose、隔离候选和挂载验证 | 已交付。历史[部署审计](container-deployment-audit.zh-CN.md)保留不变；没有切换共享环境或重建模型服务 |
| 5：回归、报告、真实手动验收 | 标准`ama run → ama eval`；有界病例并发及共享请求启动限速；固定sample/full、版本指纹、Decision v3 stage绑定、JSON/JUnit/摘要、失败和取消持久化 | 实现已交付，阶段5收尾离线644 passed、1 skipped；CI/CD新增后的全套739 passed、1 skipped。DGX三个sample各100例均尝试并评分；CDM通过，CXR/PathVQA输出验收失败。SAGE已终态但两个任务受预算限制。full尚未完成真实全集运行，因此整体门槛未关闭 |
| 6：内部回归CI | 内部PR head、main实际提交与手动任务；默认DGX Qwen运行显式启用sample；手动选任务/sample/full；现有leahai账户下独立runner目录、容器执行、串行排队、脱敏结果与30天内网日志 | 已实现[可信main协调器](ci.zh-CN.md)，mini runner已注册但未启动。待实际配置安装，以及runner网络/NAS、SHA关联、预算、取消、故障变红和报告回传验证。workflow须先进入main才可验证真实自动触发。外部fork不运行内网任务；不使用pull_request_target执行PR代码；缺失或失败不得绿灯 |
| 7：验收驱动共享环境CD | 独立消费main对应候选验收结果，将精确匹配的工具镜像/协议/数据版本提升到共享环境，保留回退 | 尚未交付。仅实际main提交通过的完整验收可以提升；PR head通过不能直接提升；部署与切换须有独立动作和证据；本次收尾不自动部署 |

依赖顺序为阶段1 → 2 → 3 → 4 → 5 → 6 → 7。阶段5代码收尾和PR整理不等于三个任务都已通过，不能把输出失败基线交给CD作为放行凭据。阶段6可以先实现失败可见的回归流程，但真实验证完成前不能宣布CI就绪。

## 阶段6/7运行链路

```mermaid
flowchart TD
  A[内部PR head / main push] --> B[现有无密钥CI]
  B --> C[可信main workflow_run协调器]
  D[main手动 sample/full] --> C
  C --> E[mini leahai独立runner目录]
  E --> F[指定SHA的harness容器]
  E --> G{工具运行代码或依赖变化?}
  G -->|是| H[Spark独立候选工具容器]
  G -->|否| I[核验显式固定工具版本]
  H --> F
  I --> F
  N[NAS固定输入/图像] --> F
  F --> J[标准run与隔离eval / 私有详细记录]
  J --> K[GitHub脱敏结果和head Check Run]
  K --> L{当前main完整sample通过?}
  L -->|是| M[Spark独立CD核验GitHub凭据与全部版本]
  M --> O[停止接收新病例 / 排空 / 提升或回退]
  L -->|否| P[不切换共享环境]
```

目前runner已注册；配置安装、默认分支workflow启用及独立CD凭据仍是运维门槛。既有模型服务保持原样。NAS清理只移动同一文件系统内的小型派生数据，验证输入锁与标准评分不变后才删除旧副本。

## 当前模型和运行范围

后续常规回归目标为DGX `dgx-qwen36`，请求现有Spark `10.214.105.106:8000/v1` 的 `qwen3.6` 基座。当前服务挂载标识为Qwen3.6-35B-A3B-FP8；别名/挂载标识不能替代权重字节级不可变身份。模型服务不由工具或harness CD重建、升级或切换。

配置显式启用MIMIC-CDM interactive、MIMIC-CXR findings、PathVQA，各100例，共300例。ROCOv2、Symptom2Disease及其他未启用任务不执行、不要求数据就绪、不计为通过。合并新benchmark不自动扩大运行范围。CXR/PathVQA沿用其现有单stage协议，不凭“interactive”名称新增观察或工具步骤。

site-v2初始共享配置为thinking=true、temperature=0、max_tokens=8192，无任务覆盖；DGX基线并发4、请求超时300秒，显式任务调用预算保持不变。配置解析、执行和报告共用resolver，普通`ama run`模型配置行为不变。详情见[配置与stage绑定](inference-and-stage-binding.zh-CN.md)。并发是独立病例worker，不是供应商异步Batch API。

2026-10-25提出的MedAI/DGX双模型600例矩阵属于历史计划，后续常规CI不自动执行该矩阵。MedAI已按用户要求停止；Discovery的CDM并发2、零间隔pilot遇HTTP429，未进入100例正式运行，作为独立模型实验保留，不能预填成绩、替代DGX验收或改变默认启用配置。SAGE已完成的独立实验及预算未执行项保留在[结果页](model-alignment-progress.zh-CN.md)。

## 阶段5剩余gate

| 门槛 | 当前证据与剩余工作 |
|---|---|
| 三任务固定sample运行正确性 | DGX CDM100通过；CXR50例缺引用/摘要，PathVQA38例无JSON、8例截断。诊断不能补造字段或放宽验收，后续新实验必须独立记录完整失败 |
| 故障与完整报告 | 已修复输出截断/传输故障分类，以及发送前统一限速、取消和429等待队列边界；644项离线测试通过。仍需将真实服务故障注入、预算/取消证据与最终CI配置逐项核对，不能用单元测试代替实机验收 |
| full真实运行 | CXR findings-test-v1为2138例/3506图、PathVQA full为6719题，均有独立输入锁；尚未完成真实全集推理与评分。CDM full的范围/版本/锁仍须明确；不以sample充当full |
| 历史成绩比较 | 当前CDM固定重建cohort已就绪并完成真实工具调用；原open100仍未逐例定位，只限制历史对照，不再阻塞当前重建sample。不同模型/协议/inference指纹不声明严格可比 |
| CI与CD衔接 | 阶段6需要已注册runner的实际配置与真实触发证据；阶段7只消费通过记录。工具、协议或依赖变化时必须先提供匹配的隔离候选，不能将代码合并视为服务已发布 |

候选准备使用阶段4部署入口，是独立可审计动作；具体自动触发与权限边界已在阶段6/7实现。NAS清理会迁移CDM小型派生文件和路径元数据，并以相同工具镜像、数据身份重建独立候选；不复制原始图像、不重新抽样、不切换共享工具环境。服务只能提供模型别名时，记录其局限，不声称完全可复现。

## 本次运维收尾记录

- 全套离线测试739 passed、1 skipped；真实独立合成tools容器的HTTP维护拒绝、已有会话调用、排空及SIGTERM清理均通过，自建容器已删除。
- CDM小型派生数据已统一到`processed/ama-evaluation/mimic-cdm/sample/{inputs,evaluation,tools,provenance}`。旧`processed/ama-regression-cohorts`已删除；39个历史路径映射可追溯，13个等字节副本在独立核验后删除，输入/评分锁和原预测不变。没有复制原始数据或图像。
- 标准评分重放：DGX CDM84/100、SAGE CDM69/100，完整scored对象逐项一致，没有新增推理。Spark新稳定候选使用相同镜像、release与数据身份，预检和清理通过。
- mini现有leahai账户的runner已注册，专用SSH连接已验证。私有配置与安装脚本已准备；配置安装需本机管理员认证。mini的NAS NFS读取仍超时，未宣称runner执行就绪。
- Spark的受信wheel、哈希锁离线依赖和实际配置已准备并验证离线安装。CD尚需独立凭据和管理员安装，没有启用timer或切换共享工具服务。
- 默认分支尚无本PR的新workflow，PR/main自动触发仍待最终合并后验证；本次不提前合并PR #20。当前失败基线不能用于CD提升。

聚合证据见[CI/CD实现验收记录](ci-cd-implementation-audit.json)。详细病例与运维记录留在内网。
