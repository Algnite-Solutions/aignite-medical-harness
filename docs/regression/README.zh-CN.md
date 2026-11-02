2026-11-02 当前自动Checks策略：仅默认启用CDM interactive与CXR findings，可靠完成评测决定Check成功，医学分数/格式/截断/tokens与上一可比Check单独展示；CD仍独立要求Decision契约。旧手动运行不作为自动比较基线，以下历史验收结论保留原策略语义。详见[当前CI策略](ci.zh-CN.md#checks表现与比较2026-11-02)。

# 统一评测环境：准备审计、部署架构、远端工具、双镜像与回归执行

2026-10-31 新配置与协议：[统一 inference 配置与运行时 stage 归属](inference-and-stage-binding.zh-CN.md)。site-v2 默认全部启用任务 thinking / 8192，Decision v3 由 runtime 绑定 turn_id；历史实验解释保持原样。

架构与执行状态更新：2026-10-31。阶段1–4已实现；阶段5已交付标准run→eval、有界病例并发与共享请求限速、统一inference配置、Decision v3与报告。CI/CD新增后的全套离线验证742 passed、1 skipped，真实合成容器维护/排空/退出验证通过；详见[实现验收记录](ci-cd-implementation-audit.json)。DGX三个固定sample各100例均完成执行和标准评分：CDM84/100且验收通过；CXR综合0.2983但50例缺引用/摘要；PathVQA binary21/49、open F1 0.016993，38例无JSON、8例截断。因此整套真实验收未通过，不能宣布Step 5全部完成。

SAGE独立评测已终止并审计：CDM100例、69/100；CXR仅尝试51例，PathVQA仅尝试43例，其余因预算未执行。后续常规回归目标是DGX Qwen；MedAI已停止；Discovery并发2、零间隔pilot遇HTTP429，未进入100例正式运行。详细结果和比较限制见[当前对齐进度](model-alignment-progress.zh-CN.md)，后续边界见[同一PR七阶段计划](implementation-plan.zh-CN.md)。阶段6[回归CI](ci.zh-CN.md)与阶段7[验收驱动CD](shared-promotion.zh-CN.md)代码已实现，正在完成实际配置和安装验证；mini runner已按leahai账户注册，尚未启动。自动触发须待workflow进入main，当前失败基线不会触发共享环境提升。

CDM使用经授权冻结到NAS的重建cohort，并在Spark端口18082的真实CDM工具服务完成会话调用；原历史open100身份仍未逐例确认。CXR/PathVQA当前任务不需要远端工具，图像来自NAS observation，不能称为已覆盖其远端工具。sample与full各自锁定，full尚未完成真实全集推理与评分。

阶段1准备审计、早期Discovery尝试、阶段4合成候选验证等历史记录见下文与对应审计文档；其中“未推理”“缺失CDM”和早期测试数仅代表当时状态，不覆盖以上当前结论。历史产物不事后改写为通过。

## 启用范围与正式配置

[regression.nas.example.json](../../benchmarks/regression.nas.example.json) 显式启用以下 sample，禁用 ROCOv2 和 Symptom2Disease：

| 任务 | 初始 sample 协议 | full 已确认范围（独立制备见阶段2记录） |
|---|---|---|
| MIMIC-CDM | 经授权固定的 reconstructed-open100-interactive-seed42-v1，四组各25例；不声称与原open100逐例一致 | 范围、数据路径及独立锁待登记 |
| MIMIC-CXR | findings100-v1，100例 | findings-test-v1，官方test全部findings合格2138例 / 3506图，首次独立冻结 |
| PathVQA | pr100，100例，49 binary / 51 open | 完整test6719题；automedbench_test_500只是子集，不作full |

注册和启用分离。新任务即使合并并注册，也不自动进入启用列表；禁用任务不要求数据，不计为通过。
sample/full 各自绑定数据范围、路径和锁；缺少 full 必须报告阻塞，不能回退 sample 或 demo。
当前NAS示例使用 `ama-regression-site-v2`，统一inference默认为thinking=true、temperature=0、max_tokens=8192；任务覆盖必须显式配置。旧site-v1保留原有解释，不能混用v2 inference字段。已提供 `ama regression list/check/run`；旧准备审计草案另存 `benchmarks/regression.preparation.example.json`。

准备审计使用：

```sh
PYTHONPATH=src:. python3 -m scripts.audit_regression_data --config /path/to/private-site.json
```

scope 字段为 `dataset`、`lock`，CXR sample 另需 `manifest`。这些字段属于旧准备审计草案，不适用于正式check配置。配置副本在受控站点维护，实际路径与凭证不入库。
脚本只读数据，不生成锁、不抽样、不调用服务，只输出聚合计数及固定错误类别；退出2表示配置或准备未完成。
准备审计可以读取 targets，因此只能在有评分数据权限的准备账户执行。它不同于 `ama regression check`：后者只检查输入身份与静态配置，不读取参考答案内容，远端就绪检查使用阶段3独立的 `ama tools check/probe`，不进入离线check。

## 历史接口与合并证据（2026-10-25/26）

以下表格保留阶段1–3审计时点。本地分支随后已同步main并包含MedAgentBench #14合并提交 `2257000`，该任务已登记但未启用；不将历史表中的OPEN状态作为当前结论。其他PR当前远端状态须在下一阶段重新核查。

2026-10-25 通过远端 `refs/heads/main` 和公开 GitHub PR API（状态及文件清单）重新核查。
以下“PR 文件清单”只证明待审代码存在，不代表接口已合并、已兼容或已验收；本分支未复制这些实现。

| 组件 / 合并状态 | 可核实接口证据 | 接入边界与缺口 |
|---|---|---|
| MIMIC-CDM，[#13 已合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/13) | main 的 [importer](../../src/ama/importers/mimic_cdm.py)、[病例工具绑定](../../src/ama/importers/mimic_cdm_tools.py)、[open benchmark](../../src/ama/importers/mimic_cdm_benchmark.py)；scorer 注册 `mimic_cdm` / `mimic_cdm_open` | 只启用原 open100 interactive；需定位原 cohort、benchmark.json 和对应病例工具数据，不能以源 interactive 目录代替 |
| MIMIC-CXR，[#12 已合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/12) | [findings100-v1 锁](../../datasets/mimic_cxr/findings100-v1.lock.json)、[完整性验证器](../../scripts/verify_mimic_cxr_snapshot.py)、[原生 scorer](../../src/ama/cxr_report.py) | sample 已离线核验；transfer manifest 私有；full使用findings-test-v1的独立锁 |
| PathVQA，[#19 已合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/19)（2026-10-23） | [pr100 锁](../../datasets/pathvqa/pr100.lock.json)、[prepare / verify 与输入及评分身份](../../scripts/pathvqa.py)、[pathvqa_v1 scorer](../../src/ama/pathvqa_score.py) | 复用身份验证，不运行现有模型脚本；full使用完整test6719的独立锁 |
| MedAgentBench，[#14 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/14) | 当前 PR 文件清单包含 `src/ama/importers/medagentbench.py`、scorer / CLI 修改和 importer / scoring / script 测试；PR 声明工具能力 | 合并后才审查实际字段、读操作、模拟提交、评分所需工具历史及远端会话映射；尚未注册或启用 |
| 检索与视觉，[#16 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/16) | 当前清单包含 `medical_tools.py`、`guideline_retrieval.py`、`image_analysis_tools.py`、`tools.py` / `runner.py` 修改及相关测试 | `Tool.on_images` 扩展曾在10月23日审阅；本次只复核文件清单。合并后再核查图像可见性、错误 / partial 映射、全文与试验搜索及视觉探针 |
| ICC，[#17 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/17) | 当前清单包含 `srrsh_icc.py`、合成 / 多模态 / NAS / 真实数据测试 | 合并后核查材料可见性与 unscored 行为；尚未注册或启用 |
| VQA-RAD，[#18 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/18) | 当前清单包含 importer、scoring、cohort export / verify 及对应测试 | 合并后覆盖 open、yes/no，明确锁与依赖；尚未注册或启用 |
| ROCOv2 / Symptom2Disease | main 已有 importer、scorer、demo；后者另有固定100协议 | 当前禁用，不据此扩大回归范围 |

阶段3在2026-10-26经代理重新核查：main仍为98e3fff，#14 / #16 / #17 / #18仍OPEN，#19已合并；新增[#21 OPEN](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/21)的标题声明MedHEB检索兼容和按episode图像绑定查询，只登记为待审扩展点，未复制实现。

后续阶段开工时仍需重新核查 main 与依赖 PR，避免把未合并提案当作稳定接口。

## 历史准备结果与明确阻塞项

2026-10-23 NAS 挂载可读；聚合结果保存在 [preparation-audit.json](preparation-audit.json)。`verified` 只表示准备检查通过，`acceptance` 为 `not_run`。

| 项目 | 2026-10-23 证据 | 待解决条件 |
|---|---|---|
| CXR sample | 100例 / 164图，通过仓库 snapshot 锁和私有 transfer manifest 校验 | mini runner 账户需独立验证挂载和只读权限 |
| PathVQA sample | 100例 / 100图，输入及评分身份核验通过 | mini runner 账户需独立验证输入与评分权限隔离 |
| MIMIC-CDM sample | 仅发现源 interactive / full-info 目录；未定位原 open100 | 原 cohort 的可读路径、权限、四组各25例身份锁及工具数据映射 |
| 三任务 full | 当时均未完成范围和锁登记 | 阶段2已为CXR与PathVQA分别制备独立锁；CDM完整范围仍待明确 |
| mini runner | 历史 runner 清单 API 返回401，未确认注册与权限 | 专用 runner group、隔离、串行、清理和网络 / token 权限 |
| Spark 工具环境 | 仅有 [历史只读运行审计](spark-runtime-audit.zh-CN.md) | 服务契约、版本、初始化产物、候选端口和真实会话验收 |
| 模型复现限制 | 发现运行别名，未取得不可变身份 | 尽量补充基础权重 revision / digest、适用的 LoRA digest 和服务配置版本；仅有别名不阻塞运行验收或 CD，但必须报告复现限制 |

挂载可读不证明 Spark 与 mini 文件字节一致，也不证明 runner 账户可访问。
另一实验账户的 home 无读取权限，不能据受限搜索声称原 cohort 不存在。
这些阻塞项如实保留到相应阶段解除，不构成部署或回归验收通过；所有阶段在同一个 PR 中累积，最终统一验收合并。

## 阶段2实际离线制备与输入预检（2026-10-25）

新的脱敏聚合结果见 [input-preflight-audit.json](input-preflight-audit.json)，与10月23日历史审计分开保存。
NAS始终只读；四个scope仅在忽略的local_data中保存约4 MiB小型metadata、分离锁和私有配置，没有本地图像、targets、eval规则或工具源数据副本。

| scope | 输入预检 | 图像引用 / 独立图像 |
|---|---|---|
| CXR sample findings100-v1 | 100例 verified | 164 / 164 |
| CXR full findings-test-v1 | 2138例 verified | 3506 / 3506 |
| PathVQA sample pr100 | 100题 verified | 100 / 87 |
| PathVQA full 完整test | 6719题 verified | 6719 / 858 |

以上只表示输入身份通过。该次审计的基础站点模型和预算为null，整体check保留blocked / 退出2；不为完成预检填入未经测量的容量参数。
随后确认MedAI DeepSeek与DGX Qwen3.6基座均运行全部启用任务，已另建两份私有模型站点配置；所需能力尚未验证、预算仍未设置，继续阻塞。配置和600条sample矩阵见[双模型站点配置](config-and-input-preflight.zh-CN.md#双模型站点配置)。历史聚合报告不改写为新模型验收记录。
MIMIC-CDM原open100仍未找到，sample / full配置保持阻塞；ROCOv2、Symptom2Disease禁用且不访问数据。
报告固定storage_mode=nas_readonly_reference、stage=input_preflight、acceptance=not_run、remote_readiness=not_checked，不代表服务或模型验收。

修订后全量离线测试269 passed（含64个新增行为测试）；强IO陷阱验证check不读评分 / 工具内容、不调用模型 / 网络 / .env。
wheel安装到独立目录后，在仓库外执行list / prepare / check通过，验证没有repo scripts依赖且不复制、链接或写入源数据。
本地文档链接与git diff --check通过。没有执行任何ama run / ama eval。

## 阶段4实际容器与NAS发布验证（2026-10-28）

完整证据见[审计记录](container-deployment-audit.zh-CN.md)及[聚合JSON](container-deployment-audit.json)。最终全量测试**375 passed in 6.63s**，包含真实loopback与实际Compose解析测试。
双角色×ARM64/AMD64四镜像实际构建/安装/禁网console验证通过；NAS完整校验/原子发布、Spark ARM64 load后独立ID/labels校验、候选readiness、mini跨主机鉴权工具会话、会话隔离/重启/清理、DB不变及容器挂载/资源边界均通过。
CXR与PathVQA各100条真实NAS输入完成infer/子进程targets不可见及独立score参考可读验证，没有复制NAS数据、没有模型调用。

镜像源码为`16df888b4dd00117d05918cc55ba5cf2c63e533f`；实际Compose验证使用`e397f36660c10eaa1af5d7f2da254e031d0d6e52`修复的YAML（仅修tmpfs解析并加测试，镜像源码未变）。
发布清单SHA为`d96f3644c3049152b994d5f4b78a054cc713242c954f2eb21a64fe5e1d7de62c`，实际image ID/包SHA及依赖锁见JSON；没有registry发布。
工具初始化是**合成100例、真实CDM适配器**，不替代缺失原open100。验证后候选已显式stop，候选容器0、原5个服务与模型服务仍运行；发布包及私有记录保留。
该次阶段4验证不包含真实模型sample/full验收；当前阶段5与后续CI/CD状态见本页开头。

## NAS权威存储与默认双镜像部署架构

NAS是数据唯一权威存储：mini不复制sample/full大图像或原始数据；本地仅保留小型元数据、锁、配置与运行记录。图片只通过显式、受限的NAS图像根只读访问；阶段4把图像资源目录ro挂到标准 `inputs/artifacts`，不挂整个含targets的dataset根。裸机未完成挂载时标准runner会报告前置缺失，不隐式复制或创建任意symlink。

两镜像先在本仓库维护，以可选依赖和独立构建目标分开安装、发布；暂不拆仓库。
2026-10-28用户确定采用NAS镜像包分发：mini按提交SHA构建并docker save，经完整hash核验原子发布独立releases目录；Spark校验后docker load，不搭建registry、不发布GHCR。两个CPU镜像目标平台为`linux/arm64`和`linux/amd64`；实际构建及依赖兼容性在阶段4审计登记。
模型 GPU 镜像与权重由现有模型服务单独管理，不纳入这两个 CPU 镜像。

| 运行单元 | 生命周期与职责 | 数据与权限 |
|---|---|---|
| mini：`ama-harness` | 每次任务使用对应被测 SHA 的镜像运行 agent、标准 run→eval、回归编排与报告；记录 PR head / base 或 main 实际 SHA | 标准评测集权威数据留NAS，mini只读受限资源映射与本地小型元数据；推理只获得输入 / 已释放 observation / 图像；评分阶段才获得 targets；输出写入独立运行目录 |
| Spark：`ama-tools` | 长驻工具服务；管理病例工具、检索、视觉能力及独立病例会话；候选与共享实例隔离 | 管理工具数据库、病例源数据、检索索引及会话状态；写操作使用会话副本，不能改动基准数据；不挂载评测 targets |
| 现有模型服务 | 独立部署、扩缩容和版本管理 | 权重独立挂载；记录可获取的模型身份及端点配置版本，只有别名时明确复现限制 |

mini 不新增远端 episode API；输入释放与评分继续使用标准本地数据集协议。
工具服务只接受当前病例和已释放证据，不能读取未来 turn 的图像或其他病例会话。
阶段2已提供分离的输入 / 评分清单、NAS资源引用与软件预检。阶段4已通过独立非root infer/score容器和最小挂载，实证CXR/PathVQA真实NAS sample输入只读、推理及其子进程无法读取targets、独立score可只读访问参考；详见[阶段4审计](container-deployment-audit.zh-CN.md)。专用CI runner账户/权限仍留阶段6配置。

代码和必要运行依赖进入镜像；数据、数据库、索引、模型权重、凭证不进入镜像层或构建上下文。
运行时显式挂载受控数据和输出目录，凭证通过环境变量或站点 secret 注入。
每次运行记录harness/tools代码SHA、实际Docker image ID、NAS镜像包SHA256/发布清单SHA、平台、基础镜像digest、依赖锁/context hash、协议/schema、sample/full data lock、工具数据/索引版本及模型身份。Docker image ID与包SHA不称registry digest；可变tag不能替代这些身份。模型只有别名时仍可运行验收和 CD，但报告必须明确无法锁定权重的复现限制，不宣称完全可复现。

保留三种开源使用方式：本地 Python 安装并使用本地工具、单机 Compose、mini / Spark 分布式部署。
本地 Python 是开发与无容器环境入口；wheel / venv 可用于这种安装方式，已不作为默认远端发布链。
Compose和双镜像的手动执行入口见[阶段4部署说明](container-deployment.zh-CN.md)；是否已构建、平台/挂载是否实际验证，须读取独立审计，不能由配置文件存在推断。

## 数据初始化与工具契约边界

数据由有权限的部署操作者显式初始化：`raw → 导入 / 建库 / 索引 → 校验 → 登记版本`。
登记记录需能关联来源锁、处理代码 / 参数版本、校验结果和只读基准产物；初始化失败不能登记为就绪。
服务启动只检查已登记版本与挂载的就绪状态，不自动导入、重建数据库或索引；缺少产物应明确失败。
工具会话使用独立可清理的状态或副本；模拟提交等写入不能修改共享基准。

阶段3已实现版本化 info、sessions、evidence、calls、delete 契约与客户端，初始化SQLite索引只在工具侧受控派生区显式执行。
info 需提供协议、代码 / 工具 schema、环境标识、工具数据及索引版本；健康接口只证明进程可访问，不证明数据与协议就绪。
契约覆盖病例隔离、调用 ID、已释放图像传输、连接 / 请求超时、TTL / 清理、取消及错误 / partial 状态。
状态性调用不能盲目自动重试；调用失败也不能被后续最终回答掩盖。
阶段3已交付上述协议、CDM适配器与合成验证；阶段4已实际部署并核验Spark候选容器、mini跨主机工具会话与生命周期，使用合成CDM登记，医学验收仍not_run。不包含尚未合并的检索/视觉工具。

## 候选部署、回归与共享环境提升

```mermaid
flowchart LR
  A[阶段4 构建并经NAS发布候选tools镜像包] --> B[手动部署独立候选环境]
  B --> C[显式初始化并核验版本]
  C --> D[阶段5 指定 SHA 的 harness run → eval]
  D --> E[真实手动验收与报告]
  E --> F[阶段6 内部 PR / main sample 自动回归]
  E --> G[阶段7 按已验收发布清单SHA与image ID提升共享环境]
```

候选工具环境必须在真实验收前部署（阶段4）；候选端口 / 环境标识、会话和输出与共享环境隔离。
阶段5使用候选发布清单/包SHA、实际image ID、data lock和模型身份执行验收，不以仅启动成功或合成测试代替真实结果。
只有针对实际main提交通过适用验收门槛的候选，阶段7才允许把共享环境切换到对应已验收发布清单/image ID，并提供上一镜像身份及对应数据版本的回退记录。PR head候选的验收不能直接作为共享提升依据；合并后须对实际main提交重新验收。
阶段4 候选发布不切换共享环境；阶段7 不能绕过 阶段5 的真实验收。

当前无密钥 Ubuntu CI 仍只运行确定性检查，默认 PR checkout merge commit，并使用 cancel-in-progress。
阶段6 的内网 workflow 单独建设：显式 checkout 内部 PR head SHA、记录 base SHA，main 测实际提交；专用隔离 runner 串行排队，不取消前一项正在运行的回归。
每次任务的harness源码/镜像身份需对应被测SHA。阶段6检测到工具代码、共享协议或依赖锁变化时，必须要求匹配版本的隔离候选；候选准备使用阶段4入口，自动触发与权限在阶段6/7独立落实，本次不自动部署。未变化时复用显式锁定工具版本；候选未就绪明确阻塞，不能静默改测共享旧版。
自动回归只测显式启用的 sample；manual 支持 sample/full 和单任务 / 全部启用任务。禁用任务不会因合并自动加入。
不对外部 fork 运行内网任务，不使用 pull_request_target 执行提交代码。

每次运行独立输出，sample/full 比较指纹分离；取消、缺失、未就绪不能显示通过。
GitHub 仅发布任务状态、计数、固定错误类别等脱敏信息；原始异常、实际路径和病例记录留在内网30天。
单病例和固定100真实试运行后再按实测设定时间、调用和费用预算，不预先承诺耗时。
未来回归命令约定：配置 / 前置缺失退出2，验收失败退出1，全部通过退出0。

## 历史执行与本次验证范围

2026-10-23 实际数据审计使用本地私有站点配置，产物为 [preparation-audit.json](preparation-audit.json)。
退出2符合预期：CXR 100例 / 164图、PathVQA 100例 / 100图已验证；MIMIC-CDM scope 尚未配置。
此结果不表示整体验收通过，也未生成医学分数。

同日隔离环境运行 `PYTHONPATH=src:. python -m pytest -q`，历史结果205 passed，包括7个准备审计测试。
阶段1在2026-10-25仅更新架构 / 计划与远端合并证据，没有重新执行10月23日的审计或全套测试。阶段2的离线制备及测试单独记录，未执行任何 `ama run` / `ama eval`。

## 历史三任务实验起点（2026-10-30）

以下保留早期实验起点，不代表当前配置或运行状态。历史open100身份阻塞保留；依当时明确指令冻结[脚本重建CDM100](cdm-reconstructed-cohort.zh-CN.md)，以独立版本和NAS锁供两个模型共用。Qwen已完成[CDM标准评分](qwen-cdm.zh-CN.md)：100/100，自动分数10/100；答案字段缺失与19例引用违规另行报告。当时Discovery以8192输出配置、并发1和有上限的冷却恢复开展三任务；该历史计划不表示现在仍有后台运行，最终与后续独立实验状态见[对齐进度](model-alignment-progress.zh-CN.md)。

当前统一命名、简单 NAS sample/full 目录及新增 importer 的 CI 契约见[数据集契约](../dataset-contract.zh-CN.md)；可移植配置见 `benchmarks/regression.nas.example.json`。
