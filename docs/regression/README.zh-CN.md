# 统一评测环境：PR1 准备审计与部署架构

架构与远端状态更新：2026-10-25。数据和 Spark 实机审计：2026-10-23，未在本次重新执行。
本次只读核对的远端 main 为 `98e3fff3fe088e3230654585a572779589f9bacf`，与准备审计代码基线一致，无需合并同步。

PR1 交付配置草案、离线审计工具、历史结果及架构决策。尚未部署工具服务、运行模型回归或完成真实验收。
后续工作按 [七个逻辑 PR 的计划与门槛](implementation-plan.zh-CN.md) 推进；PR1 不实现 Dockerfile、Compose、API 或 CI/CD。

## 启用范围与配置草案

[regression.example.json](../../benchmarks/regression.example.json) 显式启用以下 sample，禁用 ROCOv2 和 Symptom2Disease：

| 任务 | 初始 sample 协议 | full 状态 |
|---|---|---|
| MIMIC-CDM | 原 open100 的 interactive 视图，原四组各25例；不能重新抽样替代 | 范围、数据路径及独立锁待登记 |
| MIMIC-CXR | findings100-v1，100例 | 已发现 findings-test-v1，但完整评测范围及锁尚未核验 |
| PathVQA | pr100，100例，49 binary / 51 open | test 与 automedbench_test_500 的适用范围待依据协议确认 |

注册和启用分离。新任务即使合并并注册，也不自动进入启用列表；禁用任务不要求数据，不计为通过。
sample/full 各自绑定数据范围、路径和锁；缺少 full 必须报告阻塞，不能回退 sample 或 demo。
当前 JSON 是准备阶段草案，`null` 表示未配置，尚无 `ama regression list/check` 命令。

准备审计使用：

```sh
PYTHONPATH=src:. python3 -m scripts.audit_regression_data --config /path/to/private-site.json
```

scope 字段为 `dataset`、`lock`，CXR sample 另需 `manifest`。配置副本在受控站点维护，实际路径与凭证不入库。
脚本只读数据，不生成锁、不抽样、不调用服务，只输出聚合计数及固定错误类别；退出2表示配置或准备未完成。
准备审计可以读取 targets，因此只能在有评分数据权限的准备账户执行。它不是未来的 `ama regression check`：后者只检查输入身份和服务就绪，不读取参考答案内容。

## 当前接口与合并证据

2026-10-25 通过远端 `refs/heads/main` 和公开 GitHub PR API（状态及文件清单）重新核查。
以下“PR 文件清单”只证明待审代码存在，不代表接口已合并、已兼容或已验收；本分支未复制这些实现。

| 组件 / 合并状态 | 可核实接口证据 | 接入边界与缺口 |
|---|---|---|
| MIMIC-CDM，[#13 已合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/13) | main 的 [importer](../../src/ama/importers/mimic_cdm.py)、[病例工具绑定](../../src/ama/importers/mimic_cdm_tools.py)、[open benchmark](../../src/ama/importers/mimic_cdm_benchmark.py)；scorer 注册 `mimic_cdm` / `mimic_cdm_open` | 只启用原 open100 interactive；需定位原 cohort、benchmark.json 和对应病例工具数据，不能以源 interactive 目录代替 |
| MIMIC-CXR，[#12 已合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/12) | [findings100-v1 锁](../../datasets/mimic_cxr/findings100-v1.lock.json)、[完整性验证器](../../scripts/verify_mimic_cxr_snapshot.py)、[原生 scorer](../../src/ama/cxr_report.py) | sample 已离线核验；transfer manifest 私有；full 待锁定 |
| PathVQA，[#19 已合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/19)（2026-10-23） | [pr100 锁](../../datasets/pathvqa/pr100.lock.json)、[prepare / verify 与输入及评分身份](../../scripts/pathvqa.py)、[pathvqa_v1 scorer](../../src/ama/pathvqa_score.py) | 复用身份验证，不运行现有模型脚本；full 范围及锁待确认 |
| MedAgentBench，[#14 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/14) | 当前 PR 文件清单包含 `src/ama/importers/medagentbench.py`、scorer / CLI 修改和 importer / scoring / script 测试；PR 声明工具能力 | 合并后才审查实际字段、读操作、模拟提交、评分所需工具历史及远端会话映射；尚未注册或启用 |
| 检索与视觉，[#16 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/16) | 当前清单包含 `medical_tools.py`、`guideline_retrieval.py`、`image_analysis_tools.py`、`tools.py` / `runner.py` 修改及相关测试 | `Tool.on_images` 扩展曾在10月23日审阅；本次只复核文件清单。合并后再核查图像可见性、错误 / partial 映射、全文与试验搜索及视觉探针 |
| ICC，[#17 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/17) | 当前清单包含 `srrsh_icc.py`、合成 / 多模态 / NAS / 真实数据测试 | 合并后核查材料可见性与 unscored 行为；尚未注册或启用 |
| VQA-RAD，[#18 open、未合并](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/18) | 当前清单包含 importer、scoring、cohort export / verify 及对应测试 | 合并后覆盖 open、yes/no，明确锁与依赖；尚未注册或启用 |
| ROCOv2 / Symptom2Disease | main 已有 importer、scorer、demo；后者另有固定100协议 | 当前禁用，不据此扩大回归范围 |

后续 PR 开工时仍需重新核查 main 与依赖 PR，避免把未合并提案当作稳定接口。

## 历史准备结果与明确阻塞项

2026-10-23 NAS 挂载可读；聚合结果保存在 [preparation-audit.json](preparation-audit.json)。`verified` 只表示准备检查通过，`acceptance` 为 `not_run`。

| 项目 | 2026-10-23 证据 | 待解决条件 |
|---|---|---|
| CXR sample | 100例 / 164图，通过仓库 snapshot 锁和私有 transfer manifest 校验 | mini runner 账户需独立验证挂载和只读权限 |
| PathVQA sample | 100例 / 100图，输入及评分身份核验通过 | mini runner 账户需独立验证输入与评分权限隔离 |
| MIMIC-CDM sample | 仅发现源 interactive / full-info 目录；未定位原 open100 | 原 cohort 的可读路径、权限、四组各25例身份锁及工具数据映射 |
| 三任务 full | 均未完成范围和锁登记 | 独立完整范围、路径与锁，不以目录存在判定成功 |
| mini runner | 历史 runner 清单 API 返回401，未确认注册与权限 | 专用 runner group、隔离、串行、清理和网络 / token 权限 |
| Spark 工具环境 | 仅有 [历史只读运行审计](spark-runtime-audit.zh-CN.md) | 服务契约、版本、初始化产物、候选端口和真实会话验收 |
| 模型复现限制 | 发现运行别名，未取得不可变身份 | 尽量补充基础权重 revision / digest、适用的 LoRA digest 和服务配置版本；仅有别名不阻塞运行验收或 CD，但必须报告复现限制 |

挂载可读不证明 Spark 与 mini 文件字节一致，也不证明 runner 账户可访问。
另一实验账户的 home 无读取权限，不能据受限搜索声称原 cohort 不存在。
这些阻塞项允许在 PR1 如实记录并合并，但不构成部署或回归验收通过。

## 默认双镜像部署架构

两镜像先在本仓库维护，以可选依赖和独立构建目标分开安装、发布；暂不拆仓库。
默认 registry 为 GHCR，可替换为内网 registry。两个 CPU 镜像的目标平台均为 `linux/arm64` 和 `linux/amd64`；构建及依赖兼容性在 PR4 实测。
模型 GPU 镜像与权重由现有模型服务单独管理，不纳入这两个 CPU 镜像。

| 运行单元 | 生命周期与职责 | 数据与权限 |
|---|---|---|
| mini：`ama-harness` | 每次任务使用对应被测 SHA 的镜像运行 agent、标准 run→eval、回归编排与报告；记录 PR head / base 或 main 实际 SHA | 标准评测集在 mini 受控存储只读保留；推理只获得输入 / 已释放 observation / 图像；评分阶段才获得 targets；输出写入独立运行目录 |
| Spark：`ama-tools` | 长驻工具服务；管理病例工具、检索、视觉能力及独立病例会话；候选与共享实例隔离 | 管理工具数据库、病例源数据、检索索引及会话状态；写操作使用会话副本，不能改动基准数据；不挂载评测 targets |
| 现有模型服务 | 独立部署、扩缩容和版本管理 | 权重独立挂载；记录可获取的模型身份及端点配置版本，只有别名时明确复现限制 |

mini 不新增远端 episode API；输入释放与评分继续使用标准本地数据集协议。
工具服务只接受当前病例和已释放证据，不能读取未来 turn 的图像或其他病例会话。
仅在同一容器内先后运行命令不足以隔离参考答案：PR2/PR4 必须明确分开的推理和评分权限 / 挂载，推理及其子进程无法读取 targets。

代码和必要运行依赖进入镜像；数据、数据库、索引、模型权重、凭证不进入镜像层或构建上下文。
运行时显式挂载受控数据和输出目录，凭证通过环境变量或站点 secret 注入。
每次运行记录 harness / tools 的代码 SHA 和镜像 digest、平台、协议 / schema 版本、sample/full 的 data lock 摘要、工具数据 / 索引版本、模型身份。镜像可变 tag 不能替代 digest。模型只有别名时仍可运行验收和 CD，但报告必须明确无法锁定权重的复现限制，不宣称完全可复现。

保留三种开源使用方式：本地 Python 安装并使用本地工具、单机 Compose、mini / Spark 分布式部署。
本地 Python 是开发与无容器环境入口；wheel / venv 可用于这种安装方式，已不作为默认远端发布链。
Compose 和双镜像的可执行文件由 PR4 交付；本文件是架构约定，不能据此声称镜像已构建或平台已验证。

## 数据初始化与工具契约边界

数据由有权限的部署操作者显式初始化：`raw → 导入 / 建库 / 索引 → 校验 → 登记版本`。
登记记录需能关联来源锁、处理代码 / 参数版本、校验结果和只读基准产物；初始化失败不能登记为就绪。
服务启动只检查已登记版本与挂载的就绪状态，不自动导入、重建数据库或索引；缺少产物应明确失败。
工具会话使用独立可清理的状态或副本；模拟提交等写入不能修改共享基准。

PR3 定义版本化 info、sessions、evidence、calls、delete 契约及客户端。
info 需提供协议、代码 / 工具 schema、环境标识、工具数据及索引版本；健康接口只证明进程可访问，不证明数据与协议就绪。
契约覆盖病例隔离、调用 ID、已释放图像传输、连接 / 请求超时、TTL / 清理、取消及错误 / partial 状态。
状态性调用不能盲目自动重试；调用失败也不能被后续最终回答掩盖。
这些均是后续交付，当前本仓库没有已验收的远端 AMA 工具协议服务。

## 候选部署、回归与共享环境提升

```mermaid
flowchart LR
  A[PR4 构建候选 tools 镜像] --> B[手动部署独立候选环境]
  B --> C[显式初始化并核验版本]
  C --> D[PR5 指定 SHA 的 harness run → eval]
  D --> E[真实手动验收与报告]
  E --> F[PR6 内部 PR / main sample 自动回归]
  E --> G[PR7 后续 CD 按 digest 提升共享环境]
```

候选工具环境必须在真实验收前部署（PR4）；候选端口 / 环境标识、会话和输出与共享环境隔离。
PR5 使用候选 digest、data lock 和模型身份执行验收，不以仅启动成功或合成测试代替真实结果。
只有针对实际 main 提交通过适用验收门槛的候选，PR7 才允许把共享环境切换到对应已验收 digest，并提供上一 digest 及对应数据版本的回退记录。PR head 候选的验收不能直接作为共享提升依据；合并后须对实际 main 提交重新验收。
PR4 候选发布不切换共享环境；PR7 不能绕过 PR5 的真实验收。

当前无密钥 Ubuntu CI 仍只运行确定性检查，默认 PR checkout merge commit，并使用 cancel-in-progress。
PR6 的内网 workflow 单独建设：显式 checkout 内部 PR head SHA、记录 base SHA，main 测实际提交；专用隔离 runner 串行排队，不取消前一项正在运行的回归。
每次任务的 harness 镜像需对应被测 SHA。PR6 检测到工具代码、共享协议或依赖锁变化时，自动调用 PR4 的部署入口构建并部署匹配版本的隔离候选；未变化时复用显式锁定的工具版本。候选未就绪明确阻塞，不能静默改测共享旧版。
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
2026-10-25 仅更新架构 / 计划及远端合并证据，校验文档链接、一致性和 `git diff --check`；未重新运行上述数据审计、全套测试或任何 `ama run` / `ama eval`。
