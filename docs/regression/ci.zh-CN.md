# Private仓库的DGX回归CI

实现位于 `.github/workflows/regression.yml` 与 `ama.regression.ci`。本阶段使用GitHub Private仓库、Free计划、mini现有leahai账户、独立运行目录和Docker，不要求付费分支保护，也不使用VM或新增macOS账户。宿主账户并未隔离，运行目录和Docker边界不能表述为独立OS账户隔离。代码交付不表示runner实机触发已通过；账户、Docker权限、NAS挂载、SSH和真实事件链仍需运维验证。历史报告保持原样；当前策略由评测是否可靠完成决定Check成功，模型表现单独报告。

## 可信协调与触发

现有无密钥CI保留。它接收内部PR打开/更新/重开和main push；新workflow通过默认分支的 `workflow_run: completed` 收到这些事件，不要求前置CI成功才运行回归。协调器只checkout并运行可信main源码，另一个独立checkout提供被测head的git blobs；PR代码只进入Docker构建和推理/评分容器，不在宿主执行其pip安装或脚本，也不挂载宿主socket/home/发布凭据。

入口和Python事件校验双重拒绝公开仓库、外部fork、其他事件类型；PR使用head SHA并记录base SHA，不用merge SHA。main使用触发CI记录中的实际提交。manual只允许main上的workflow_dispatch，可选sample/full和单任务/全部启用任务；manual结果不能用于自动CD提升。

全仓库共用串行concurrency组，`queue: max`、`cancel-in-progress: false`。GitHub最多保留100个等待项，超过容量的取消属于未完成，不是通过；见[GitHub排队文档](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency)。原无密钥CI自身取消时，completed事件仍交由回归协调器处理；runner离线、平台未触发或手动取消必须显示缺失/取消记录，不能补成绿灯。工作流首度使用前必须已存在于默认分支。

## 稳定运维路径与配置

复用现有账户 `leahai`，runner标签 `self-hosted, macOS, ARM64, ama-mini`。固定配置 `/usr/local/etc/ama/ci.json`，Python环境 `/Users/leahai/ama-ci-runtime/venv`，每次运行目录 `/Users/leahai/ama-ci-runtime/runs/<run_id>-<run_attempt>`。不挂载整个用户home，不使用临时venv或 `/private/tmp` 配置。运维JSON及其父目录由root管理，当前用户不可直接改写；安装这些文件仍需本机sudo。

[运维配置模板](../../deploy/examples/ci-operator.json)中的图像和评分路径是必须替换的占位符，不能直接当作就绪配置。配置分别白名单允许输入目录、仅图像资源目录、评分/工具资源目录。正式infer只挂输入与图像，score容器才挂参考答案并禁网；既有容器入口不挂整个NAS。密钥仅来自runner服务环境变量；Spark候选token由远端工具账户的私有token文件读取，SSH参数和日志不含token值。

原site配置决定启用集合，默认仅CDM interactive、CXR findings各100例；PathVQA 不进入内网 CI，通用任务注册与显式本地配置支持保留。操作员execution配置显式选择 `dgx-qwen36`、`qwen3.6`、`http://10.214.105.106:8000/v1`、`qwen_chat_template`。样本任务统一thinking=true、temperature=0、max_tokens=8192、并发4、请求超时600秒；CDM每turn最多24调用，CXR最多1调用。任务预算CDM120分钟、CXR60分钟，suite210分钟；workflow240分钟留出构建和清理时间。

2026-11-09 的 #22/#29 内网回归中，CDM 在 3600 秒停止时分别仅完整处理 78/100、71/100 例；CXR 分别有 1、2 次模型请求超时。两轮评分均成功。这些记录支持增加执行时间余量，当前上限尚待重新跑完 sample 验证。修改只影响运行时限，推理参数、样本、评分和验收条件保持原有配置。未执行、传输失败和预算耗尽仍令检查失败。记录见 [#22](https://github.com/Algnite-Solutions/aignite-medical-harness/actions/runs/42611144645) 和 [#29](https://github.com/Algnite-Solutions/aignite-medical-harness/actions/runs/42611133530)。

full仅手动选择，使用独立scope、锁、操作员明确的预算和既有测量前提，不回退sample。操作员指定full suite预算，workflow最多72小时留出构建/清理裕量；数据未准备、测量不满足或预算不足均明确失败。当前尚未完成真实full全集验收。

## 镜像与工具版本

每个被测SHA都通过既有 `export_context → build_images` 从提交allowlist构建arm64镜像，并记录release/image/context身份。实际执行使用该提交导出的只读源码，前后核验哈希，不拿旧镜像加可变checkout声称构建了新SHA。

工具与harness目前共享同一Python wheel/CLI，故保守地比较整个 `src/ama/`、pyproject、deploy和dockerignore与操作员显式pin的工具code SHA；不声称精细识别了只影响工具的源码。纯文档/测试变化可以复用pin。变化时复用既有NAS发布、远端 `import_release/deploy` 入口建立独立候选；没有变化则仅执行pinned候选status/readiness校验。缺pin、旧commit不可读取、版本不匹配、端口冲突或服务未就绪均阻塞，不静默降级。harness与tools允许独立release身份；旧execution未配置独立tools字段时保持原行为。

候选端口从操作员限定范围按run identity选择，冲突失败，不覆盖共享服务。PR或失败run清理本次新建候选；成功main全启用sample保留候选供独立CD消费者核验。复用的pinned候选从不由该run清理。不会重建或切换模型服务。

## 脱敏报告和CD边界

详细病例、工具记录、原始stderr留mini私有目录。GitHub只上传重建后的白名单聚合report.json、JUnit与摘要，不上传原始regression目录或日志。每次运行清理30天前已完成run；保留候选的run也删除过期详细病例日志，只保留部署身份供运维处理。长期没有新任务时应由运维定时调用同一保留策略。

只有push-main、sample、完整启用集合可靠完成且deployment_eligible=true（所有任务仍满足可解析Decision、合法引用/合法abstention及摘要契约），才生成独立 `ama-main-acceptance` artifact，含 `acceptance.json` 和脱敏 `report.json`。receipt绑定collector run/attempt、源CI run/attempt、head/base、site字节摘要、report字节摘要、source摘要及candidate规范化摘要。它是验收提案，不是凭本地JSON自述就能放行的签名。

阶段7的独立operator使用自己的GitHub权限，验证collector来自可信默认分支workflow、源CI确为当前main的push、两次run状态与SHA、artifact归属/字节摘要、完整启用集合、工具/协议/数据身份。只有全部一致才能提升；manual、PR、过期main、缺记录、失败和取消不能提升。CI没有共享环境CD凭据，也不直接调用promotion。

## mini 安装与首次启用

实际私有配置已在 mini 的 `local_data/ci-cd-stage6-20261031/` 准备，目录不进 Git，密钥文件不输出到日志。`scripts/install_mini_ci_config.py --check-only --staging <目录>` 只验证安装材料，不把它表述成服务就绪。管理员安装命令使用该脚本的 `--staging` 参数；它将配置安装到 root 管理的 `/usr/local/etc/ama`，凭据放到 leahai 的私有运行目录，并写入 `org.aignite.ama-ci` LaunchDaemon。脚本不加载 launchd、不启动 listener。

可信 `regression.yml` 和协调器必须进入默认分支后，才可验证真实自动回归触发。PR 中尚未合并的工作流不能接收这里设计的可信 `workflow_run`；listener 注册在线不等于自动验收已通过，本地合成验证和手动运行也不能代替 GitHub 的真实触发与 CD 证据。操作员可在 NAS、Docker、SSH 和配置就绪后单独加载并启动 launchd，无额外手动确认标记；启动器检查配置和凭据权限及 NAS 可读性。当前不合并计划不变。复用 leahai 与其 Docker daemon，仍不是独立系统账户隔离。

runner 的 launchd 环境显式设置 GitHub HTTP/HTTPS 代理 `127.0.0.1:7897`，并将 loopback 与 DGX 地址加入 NO_PROXY；内网模型和工具请求不绕经 GitHub 代理。

本机已准备私有staging；可使用runner专用Python执行管理员安装（无需系统Python）：

```sh
sudo /Users/leahai/ama-ci-runtime/venv/bin/python scripts/install_mini_ci_config.py \
  --staging /Users/leahai/aignite_medical_harness/local_data/ci-cd-stage6-20261031
```

只安装配置和服务定义，不创建账户、不启动listener；启动前应验证 NAS 可读。实际运行结果见[DGX Qwen 结果](model-alignment-progress.zh-CN.md)。

## 实时进度（mini → GitHub）

可信 mini 协调器默认每60秒更新同一 `AMA private regression` Check Run 的 output，并在 Actions 日志输出脱敏聚合表。阶段变化立即写本地 `public/progress.json` 和简短日志；GitHub仍按60秒节流。阶段包含预检、镜像构建、候选准备、推理、评分、清理与执行结束，显示当前 benchmark、耗时及距上次进度变化的秒数。它不是剩余时间预测。

每个 benchmark 显示完整处理病例数/总数、运行中 worker 数、执行失败病例数、中断病例数及可解析 Decision 数/总stage数。完整处理表示每个stage都已尝试，可以包含答案错误或无效格式；它不等于验收通过。执行失败计数包括模型API/运行异常、调用预算耗尽、工具或清理失败，不把医学答错或 `invalid_decision` 计入环境失败。运行中是已提交但尚未收尾的独立worker；未启动或有未执行/中断stage的病例不计为完整处理。医学分数仍由原评分入口决定；CI只判定可靠评测完成，CD独立要求Decision契约。

并发scheduler在已有调度边界原子写入无病例ID的聚合 `progress.json`，不新增推理循环、不改已有记录和评分。宿主拒绝符号链接、FIFO、过大/多义文件和越界数字，只重建固定阶段/任务名及整数计数。详细消息、图像、路径、病例ID、工具参数、凭据均不进入进度。旧提交没有此快照、快照无效或硬终止后仍记录活动worker时显示计数不可用，不猜测为已完成。

初始Check创建失败不阻止本地评测；后续上传错误只输出固定提示并在下一周期继续尝试，不改变验收结果。GitHub token仅注入可信协调器步骤，不放入harness/tools容器。每次上传由可终止的短命进程执行（总预算12秒，单请求5秒），退出/取消时先停止上传子进程并收尾发布线程。实时PATCH只更新output，不写status/conclusion，并拒绝更新已completed的Check。workflow末尾仍以原验收结果和job状态写最终结论；进度本身不能用于CD放行。

此实现需随PR进入默认分支后才能验证真实workflow事件链。离线合成进度、模拟GitHub API和停止上传子进程的测试不代表临床回归或自动触发已经通过。

## Checks表现与比较（2026-11-02）

默认自动范围完全由site的enabled决定，当前是MIMIC-CDM interactive与MIMIC-CXR findings。自动与手动 workflow 均仅支持 CDM/CXR，后续改变范围须显式修改实现和配置。医学低分、非JSON、引用/摘要缺失和明确归因到成功模型请求的输出token截断只报告，不单独令Check失败；基础设施、数据/评分/隔离错误、缺记录、未知失败、传输失败、取消和运行预算耗尽仍失败。空final只有同stage成功终末请求的stop/length证据及明确空文本错误才能归因模型输出，不由其他stage的length推断。

Checks主表列出任务状态/记录stage数、CDM自动诊断准确率（正确数/总病例）、CXR case mean、observation F1与ROUGE-L；不以complete_submission_score作为主分。输入/输出token均值分别只以成功且有该usage字段的模型请求为分母，并显示coverage；缺usage为unknown。截断率以所有模型请求中finish_reason=length计数，finish缺失时率为unknown并显示已知数量。strict格式比例分母为所有预期stage，缺失输出保留分母；parsed单独列出，不能把解析修复等同严格格式遵循。

本PR的自动Check作为第一条基线，首次显示first_check_no_previous_baseline。比较只从同repository可信mini运行目录中选择带finished标记、版本化reporting_policy和CI事件来源的public报告；旧手动实验及历史重评分报告不导入、不重写。按可信finished.json的finished_at寻找最近的可比Check（Actions run ID与Check ID不混合排序），不要求其成绩高或status=passed；无可比记录时显示缺失或不同的具体身份字段。sample/full、输入/评分锁、scorer及其实现依赖hash、实际模型配置、inference、实际prompt协议hash、并发/请求限制、恢复策略和适用工具release/probe策略必须一致。scorer依赖hash保守覆盖scorer、CLI评分入口、data/Decision schema、importers及vendor实现；此保守hash也会使其他任务的scorer/importer变动触发不可比；harness源码与镜像SHA作为审计身份保留，但不单独阻止跨提交比较。工具实现改变仍不可比。可变模型别名不能保证权重完全复现。

可比记录显示run链接、head SHA及医学分数/token均值/截断率/strict格式差值，不设置性能cliff。Check成功不自动生成CD提案；缺deployment_eligible时fail closed，现有promotion的逐项契约、完整性、身份与可信来源校验继续生效。

本PR按新策略完成的首条真实人工创建Check可由可信宿主显式保存为manual_check种子：先GET GitHub Check，核验completed、repository、head与真实Check ID，再调用store_manual_baseline保存版本policy、验证身份及完成时间。该新版种子可供未来自动Check比较；历史manual无新版policy不导入。种子强制deployment_eligible=false，不生成CD receipt，网页链接使用真实Check的/runs/<check_id>。
