# AI Studio：Qwen 模型下载与部署



## 2026-10-28 13:47 当前：三台12副本与全test复现实验

`workflow_63450194` 已恢复为主机 `gpulingjun033180166063.et15`、4张L20X（每卡143771MiB）。新SSH59477；本地38000–38003分别转发远端8000–8003。与原H20（53139／8000–8003）及第二H20（53137／48000–48003）合计12个Qwen3.8-27B单卡BF16副本。

本次恢复使用已有ssctl登录态；首次连接被本机代理路由阻断，仅在ssctl子进程移除代理变量后连接成功，没有重置或读取钥匙串。模型67800007/140500046重新下载到本机 `/home/admin/Qwen3.8-27B`，31文件SHA与其他机器完全相同，18分片/1199张量校验通过。环境重建并锁定为与其他机器一致的SGLang0.5.10.post1/Torch2.9.1+cu128/Transformers5.3.0，四副本文字、Thinking、工具循环和视觉验收通过。

加载前停止本机原占卡6465。重新安装GPU空闲守护PID20694，绑定本次主机和GPU UUID，仍为连续零利用率1800秒门槛。部署记录在 `local_data/aistudio/recovery_63450194_qwen38_20261028/`；远端仍为 `/root/deploy_qwen38_27b_20261028/`。共享池与UI已更新为12副本、总64请求/每副本8，健康检查12/12；新机器确有实验请求，未仅停留在models健康检查。

用户授权用Qwen3.8-27B重新执行MedThinkVQA全720例×8次直接VLM置信度实验，主分析为13项metric与正确率的Pearson/Spearman、病例bootstrap、散点/OLS及与原9B的共同病例子集对比。新实验独立目录：

`runs/experiments/medthink720_qwen38_direct_vlm_confidence_20261028_1326/`

全部5760份VQA重新生成，不复用旧9B答案。病例文本、5845张原图、提示词、指标公式、P(True)单token例外和评分标准保持原流程；v4诊断提取及显式自评解析从一开始使用。**实验采样保持旧值presence_penalty=1.5；网页新模型默认仍为官方值0，二者独立，不能混用。** 用户明确选择生成、置信度测量、语义聚类及参考裁判都用Qwen3.8-27B，故比较报告必须注明裁判变化，不能把差异单独归因于回答模型。

开始使用原8端口；第三台验收后通过 `execution_revisions/three_hosts_63450194_20261028/` 增至12端口。只停止旧worker的新派发，保留在途响应和缓存；切换前6个完整病例SHA未变，后续真实trace核实12端口共同推理。原始冻结plan/snapshot不改，实际12端口与1800秒客户端超时在revision/plan.json和active_execution.json。超时调整针对一次实际600秒连接超时；输出长度、采样与传输重试次数不变。

原始API响应无损gzip存储，含reasoning/logprobs与请求原图；每病例保存trace.jsonl、全部8答案及13项评分。缺失不填0，生成后的无效/空诊断不重抽。每组数据、模型/裁判身份、参数和baseline SHA独立保存。原9B原版及修订版1446个结果/汇总/协议文件SHA复验不变。

完成后机器端本地监督程序恢复占卡；纯文件后处理watcher自动生成各metric的图表、共同病例对照及桌面 `MedThinkVQA_Qwen3.8_vs_Qwen3.5_置信度相关性对比_20261028.md`，不创建GPT定时汇报。运行进度见progress.json，主入口report.html；最终对照入口analysis/qwen35_comparison/report.html。13:47快照为20/720例、160回答、159有效标签，不能作为最终结果。

## 2026-10-28 12:57 历史：Qwen3.8-27B，双 H20 共8副本

用户最新指定的模型为 **Qwen3.8-27B**，ModelHub 模型ID `67800007`、版本ID `140500046`。先前 Qwen3-30B-A3B 已下载但未部署；它不属于当前服务池。下文9B部署均为历史记录。

| workflow | 主机 | GPU | SSH | Mac API端口 |
|---|---|---|---|---|
| 63360322 | gpulingjun033184124002.sa127 | 4×H20-3e，143771 MiB/卡 | 53139 | 8000–8003 |
| 63430098 | gpulingjun033181226001.sa127 | 4×H20-3e，143771 MiB/卡 | 53137 | 48000–48003 |

`workflow_63450194` 被平台标记为没有有效机器，已从默认池和UI启动转发中移除。本次只部署上述两台在线机器。

### 本地盘下载

```bash
# 原H20使用 /opt/conda/bin/modelhub；另一台使用 /root/venvs/modelhub/bin/modelhub
modelhub download -mid 67800007 -vid 140500046 \
  -local-path /home/admin/Qwen3.8-27B
modelhub download list
```

要求实际下载到本地盘时不加 `-enable-mount`。本次两台路径均实查为本机overlay文件系统，无OSS/NFS挂载、无模型文件符号链接。每台约52GiB、18个safetensors分片、1199个索引张量；31个文件SHA256在两台完全相同，并验证张量边界和总字节数与索引一致。

### 当前服务

每台GPU0–3分别对应远端8000–8003，均为BF16/TP1，context-length=262144，mem-fraction-static=.80，max-running-requests=16；工具解析器 `qwen3_coder`，reasoning解析器 `qwen3`。Qwen3.8支持图像输入，主Agent与图像专家统一使用新模型。

```bash
CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/usr/lib64:${LD_LIBRARY_PATH:-} \
/root/venvs/sglang/bin/python -m sglang.launch_server \
  --model-path /home/admin/Qwen3.8-27B --served-model-name Qwen3.8-27B \
  --host 0.0.0.0 --port 8000 --tp-size 1 \
  --context-length 262144 --mem-fraction-static .80 --max-running-requests 16 \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3 --trust-remote-code
```

环境沿用已验证的SGLang0.5.10.post1、Torch2.9.1+cu128、Transformers5.3.0。本次模型配置声明的架构仍为Qwen3_5ForConditionalGeneration，已实际完成文字/图像推理；不是仅按架构名称推断兼容。

采样使用[Qwen3.8官方Thinking配置](https://huggingface.co/Qwen/Qwen3.8-27B)：temperature=1、top_p=.95、top_k=20、min_p=0、presence_penalty=0、repetition_penalty=1，enable_thinking=true；本项目输出预算仍为32768。旧9B的presence_penalty=1.5不沿用到新模型。

### 本地共享池和验收

`ama.json` 默认池为上述8副本，总在途上限64、每副本8；健康检查必须返回Qwen3.8-27B，旧模型不会混入。`qwen38`/`qwen38-b`为明确的新模型别名，原`qwen35`/`qwen35-b`保留为兼容别名、实际API模型均已更新，旧实验冻结配置不修改。网页显示新模型名。

8个端口分别完成Thinking、结构化工具调用、工具结果续答和合成图片测试；另通过本地共享池并发8个独立请求，实际覆盖全部8个端口，均有正确数值最终正文和reasoning。图片验收仅检验基本视觉链路，不能作为医学诊断准确率。

保留的异常：63430098/8002第一次“只回复READY”请求finish_reason=stop，仅有reasoning、无正文。未从reasoning伪造答案；原始响应与validation_initial.json保留，后续独立算术问答、工具/图像测试及8路池测试均通过。该主机验收状态明确为passed_with_observed_empty_response，不宣称没有空响应。启动期间的端口TIME_WAIT与一次重复拉起失败也保留原日志；最终按实际监听PID核对服务记录。

部署根：远端两台均为 `/root/deploy_qwen38_27b_20261028/`。本地镜像、原始验收请求/响应、文件SHA、运行环境与切换前配置：`local_data/aistudio/deploy_qwen38_27b_20261028/`。主要入口为deployment_validation.json、cross_host_integrity.json、local_pool_smoke.json、web_readiness.json。

### 占卡与恢复

验收后两机占卡已恢复：63360322 PID186688、63430098 PID253983，实查8卡均100%。PID是本次快照，使用前仍须核验命令。机器端原30分钟空闲守护保持运行；网页新任务先release、最后任务结束后检查并restore。直接调用API前自行停止占卡：

```bash
/root/venvs/sglang/bin/python /root/deploy_qwen38_27b_20261028/occupancy_control.py stop
# 确认没有真实任务后恢复
/root/venvs/sglang/bin/python /root/deploy_qwen38_27b_20261028/occupancy_control.py start
```

旧9B及30B下载文件保留，历史实验与原始结果不改写。

## 2026-10-27 17:18 历史共享推理资源

| workflow | 当前硬件 | SSH | 本地API端口 |
|---|---|---|---|
| 63360322 | 4张H20-3e | 50607 | 8000–8003 |
| 63450194 | 4张L20X | 50951 | 38000–38003 |
| 63430098 | 4张H20-3e | 65457 | 48000–48003 |

共12个Qwen3.5-9B TP1副本均已接入全720例直接VLM实验，8病例并行、64请求总上限、每副本8。trace已核验12个端口均有真实实验请求，切换前128例原结果SHA保持不变。原始冻结配置和本次运行修订分别保留；本次改变的是执行资源，生成参数与13指标定义不变。

三台均安装机器端GPU空闲守护，连续30分钟采样为0且无真实任务才启动占卡；实际推理优先。详情见 [gpu-idle-guard.zh-CN.md](gpu-idle-guard.zh-CN.md)。当前三台都在推理，未运行占卡。

## 2026-10-27 16:48 恢复：4 张 L20X

状态：16:55四副本全部通过本地验收；文本、Thinking、结构化工具调用及读图通过，15文件SHA和775张量/4分片验证通过。

用户重新取得的 `workflow_63450194` 已变更为主机 `gpulingjun033180172032.et15`、4张L20X（各143771 MiB、驱动570.148.08），当前SSH为 `ssh -p 62155 127.0.0.1`。原8卡实例的本地模型和环境均未保留。占卡7233已实查四卡100%，安装/下载期间保留，加载前由部署程序核验PID及启动时间后停止。

本次部署根为 `/root/deploy_qwen35_l20x4_63450194_20261027_1646`，ModelHub仍使用41900022/112800061并实际下载到本地 `/root/models/Qwen3.5-9B`。GPU0–3对应远端8000–8003；本地只开放38000–38003，模型名均为 `Qwen3.5-9B`，TP1、262144上下文、两个parser与官方Thinking参数沿用。

```bash
cd /Users/rongcanpei/Desktop/aignite-medical-harness
bash scripts/connect_aistudio_l20x4.sh 62155 start
bash scripts/connect_aistudio_l20x4.sh 62155 status
```

实际推理前在新机器运行部署根的 `occupancy_control.py stop`；推理完成且空闲后运行 `start`。控制程序使用 `/root/venvs/sglang/bin/python`。本地记录在 `local_data/aistudio/deploy_qwen35_l20x4_63450194_20261027_1646/`；旧8卡的验收记录独立保留在下节历史目录。

## 2026-10-27 16:35 当前新增：8 张 L20X、8 个副本

**16:42状态更新：AI Studio返回workflow_63450194“没有有效的机器”。下述部署及验收于16:35成功完成，约16:40连接失效；本地38000–38007目前不可用，失效转发已关闭。恢复该资源后须核对主机、模型本地文件和新SSH端口，再重新接通。原始验收和故障记录均保存在本地同名部署目录。**

当前 `workflow_63450194` 是主机 `gpulingjun033214153126.et15`，8张NVIDIA L20X，每卡143771 MiB，驱动570.148.08；SSH为 `ssh -p 56248 127.0.0.1`。下文同workflow的8张L20等配置属于历史实例。原H20的全test实验继续使用其8000–8003。

模型使用ModelHub固定41900022/112800061，已实际下载到机器本地overlay磁盘 `/root/models/Qwen3.5-9B`。15个文件SHA256、4个safetensors分片与775个张量索引及边界均校验通过。隔离环境为 `/root/venvs/sglang`，SGLang0.5.10.post1、Torch2.9.1+cu128、Transformers5.3.0、FlashInfer0.6.7.post3，`LD_LIBRARY_PATH`以`/usr/lib64`优先。

GPU0–7分别运行远端8000–8007：TP1、context_length=262144、mem_fraction_static=.80、max_running_requests=16，保留qwen3_coder工具解析器及qwen3 reasoning解析器。Mac38000–38007分别转发至对应远端端口，API基础地址为 `http://127.0.0.1:38000/v1` 至 `http://127.0.0.1:38007/v1`，模型名均为 `Qwen3.5-9B`。

恢复或检查这组独立转发：

```bash
cd /Users/rongcanpei/Desktop/aignite-medical-harness
bash scripts/connect_aistudio_l20x8.sh 56248 start
bash scripts/connect_aistudio_l20x8.sh 56248 status
```

8个本地端口均已真实通过文本、非空reasoning、结构化函数调用、工具结果续答、合成图片文字及颜色验收，共32个请求。原始请求、响应、reasoning和SHA位于 `local_data/aistudio/deploy_qwen35_l20x8_63450194_20261027_1625/validation_38000/` 等目录，汇总为同目录 `validation.json`。合成图测试只验证基本视觉/指令链路。

远端部署根为 `/root/deploy_qwen35_l20x8_63450194_20261027_1625`，本地同名目录保存完整性证明、锁定环境、服务PID/命令/日志、端口映射和验收记录；远端 `serve_eight_tp1.py` 启动全部8个服务。

加载前已核验并停止用户启动的占卡7880及全部后代；验收完成、8个服务队列为空且两次GPU利用率为0后恢复空闲占卡。直接请求这些模型端口前，先在**新机器**执行 `stop`；实际任务完成并确认空闲后执行 `start`。模型服务在交接时保持运行：

```bash
/root/venvs/sglang/bin/python \
  /root/deploy_qwen35_l20x8_63450194_20261027_1625/occupancy_control.py stop

/root/venvs/sglang/bin/python \
  /root/deploy_qwen35_l20x8_63450194_20261027_1625/occupancy_control.py start
```

当前占卡PID/日志以部署根 `occupancy_status.json` 和 `gpu_load_test.pid` 为准。本次新增8个独立本地端口；正在跑的全test实验仍使用原H20四副本。

## 历史部署与通用步骤

模型来源使用用户指定的 AI Studio ModelHub：模型 ID `41900022`、版本 ID `112800061`。使用说明：[ModelHub 文档](https://yuque.antfin.com/aii/aistudio/engp31ihf5o2hk81)。实例已有登录环境时直接使用 CLI，不读取或复制密钥。

## 下载到机器本地盘

隔离安装下载工具，避免影响推理环境。当前包在全新 venv 中还需要补齐运行依赖：

```bash
/opt/conda/bin/python -m venv /root/venvs/modelhub
/root/venvs/modelhub/bin/python -m pip install -U \
  aistudio-modelhub requests packaging tabulate pycryptodome \
  -i https://pypi.antfin-inc.com/simple/

/root/venvs/modelhub/bin/modelhub download \
  -mid 41900022 -vid 112800061 \
  -local-path /root/models/Qwen3.5-9B

/root/venvs/modelhub/bin/modelhub download list
df -PT /root/models/Qwen3.5-9B
readlink -f /root/models/Qwen3.5-9B
```

`/root/models/Qwen3.5-9B` 应落在本机本地文件系统，不能是 `/ossfs`、NFS 或指向它们的符号链接。不要把模型权重或下载缓存放到 `/ossfs/workspace`。本地盘随实例释放可能丢失，重建时重新执行上面的固定版本下载。

用户提供的挂载命令也保留如下，**仅供明确需要只读挂载时使用**：

```bash
modelhub download -mid 41900022 -vid 112800061 \
  -enable-mount -local-path /home/admin/Qwen3.5-9B
modelhub download list
```

`-enable-mount` 的 CLI 说明是「优先使用挂载方式（挂载文件只读）」。要求权重实际下载到本地盘时应去掉它；仅指定 `-local-path` 不能证明没有挂载。

## 推理环境与 GPU

2026-10-26 的新实例是 `workflow_63430098`，主机 `gpulingjun033180173072.et15`，4 张 NVIDIA L20X，每张 143771 MiB，计算能力 9.0，驱动 570.148.08。SSH 入口当时为 `ssh -p 61228 127.0.0.1`；无需密码，交互连接使用 PTY 后按一次回车。端口和主机可能变化，恢复前须重新核查。

隔离环境位于 `/root/venvs/sglang`。沿用已验证的锁定依赖：SGLang `0.5.10.post1`、Torch `2.9.1+cu128`、Transformers `5.3.0`、FlashInfer `0.6.7.post3`、sglang-kernel `0.4.1`。完整锁文件与安装脚本在本仓库 `local_data/aistudio/deploy_qwen35_l20x_20261026_1205/`。

本次 L20X 使用 `LD_LIBRARY_PATH=/usr/lib64:${LD_LIBRARY_PATH:-}`。旧 A800 的 470 驱动实例使用过 CUDA compat 库优先，不能照搬到这台机器。

## 四个单卡副本

| 远端端口 | GPU | TP | 模型名 |
|---|---|---|---|
| 8000 | 0 | 1 | Qwen3.5-9B |
| 8001 | 1 | 1 | Qwen3.5-9B |
| 8002 | 2 | 1 | Qwen3.5-9B |
| 8003 | 3 | 1 | Qwen3.5-9B |

每个副本的启动参数如下，替换 `GPU`、`PORT`：

```bash
CUDA_VISIBLE_DEVICES=GPU \
LD_LIBRARY_PATH="/usr/lib64:${LD_LIBRARY_PATH:-}" \
/root/venvs/sglang/bin/python -m sglang.launch_server \
  --model-path /root/models/Qwen3.5-9B --served-model-name Qwen3.5-9B \
  --host 0.0.0.0 --port PORT --tp-size 1 \
  --context-length 262144 --mem-fraction-static 0.80 \
  --max-running-requests 16 --trust-remote-code \
  --tool-call-parser qwen3_coder --reasoning-parser qwen3
```

必须保留两个解析器：Agent 需要结构化 `tool_calls`，Thinking 需要 `reasoning_content`。请求参数沿用本项目配置：temperature=1、top_p=.95、top_k=20、min_p=0、presence_penalty=1.5、repetition_penalty=1、max_tokens=32768、`chat_template_kwargs.enable_thinking=true`。

部署记录放在机器本地 `/root/deploy_qwen35_l20x_20261026_1205/`：锁定环境、ModelHub 下载记录、逐文件 SHA256、四分片和张量索引校验、服务 PID/命令、每端口日志。`serve_four_tp1.py` 一次启动四个副本，启动前要求环境与权重校验通过。

## 验收与本机访问

`/v1/models` 返回只表示服务已响应。还须在每个副本真实检查文本回答、Thinking、结构化工具调用、工具结果续答，以及合成图片的文字和颜色。保存原始请求/响应，不重抽失败答案来掩盖问题。

Mac 为这台实例使用独立的 `48000–48003` 转发到远端 `8000–8003`，API 基地址为 `http://127.0.0.1:48000/v1` 等。原 H20 的 `8000–8003` 和 embedding `8100` 保持原用途。隧道入口脚本为 `scripts/connect_aistudio_l20x.sh`。

前端已通过 `ama.json` 的 `web_pool` 把两台机器组织成默认的“Qwen3.5-9B · 8 GPU 共享池”。所有页面共享调度与GPU任务计数，Search默认总请求并发32、每副本上限4。前端任务开始时自动停止两台占卡，最后一个任务完成后再核查并恢复；直接通过curl或其他程序访问模型端口时仍须自行先停占卡，因为这类请求不经过前端的任务管理。

占卡与真实工作分开：安装/下载期间可以占卡；模型加载、推理和验收前停止经核验的 `/ossfs/workspace/gpu_load_test.py` 及其 worker。完成后，仅确认本实例没有实际任务且四卡连续空闲时才恢复。不要把模型常驻占显存当成推理，也不要因服务在线就声称占卡已关闭。

本实例提供一次性的占卡控制脚本，不做定时报告。`start` 核查四服务 `/v1/loads`、GPU 进程归属以及间隔 5 秒的两次零利用率；`stop` 只停止经命令核验的占卡主进程及其 worker。新推理任务开始前先执行 `stop`，任务结束确认空闲后执行 `start`：

```bash
/root/venvs/sglang/bin/python \
  /root/deploy_qwen35_l20x_20261026_1205/occupancy_control.py stop

/root/venvs/sglang/bin/python \
  /root/deploy_qwen35_l20x_20261026_1205/occupancy_control.py start
```

占卡 PID、启动检查、日志路径与验证结果保存在同目录 `occupancy_status.json`；当前进程必须重新核验，不能照搬历史 PID。


## 2026-10-26 17:54 当前实例：H20 四卡＋A100 两卡

此前 L20X 已回收，上文八副本为历史部署。当前新增 workflow_63180104 为2张 A100-SXM4-80GB，SSH50148，主机 kmaker-55-033137103105。新机通过ModelHub固定41900022/112800061下载至本地 ext4 `/root/models/Qwen3.5-9B`，15文件SHA、775张量/4分片边界验证通过。独立 `/root/venvs/sglang` 沿用锁定版本；该旧驱动470.82.01实例使用 `/usr/local/cuda/compat:/usr/lib64`，实测driver API12040、实际文本/工具/视觉推理均通过，不照搬H20的库优先级。

远端8000/GPU0及8001/GPU1为TP1独立服务，context262144、BF16、mem .80、max-running16，两个parser保留。Mac本地18000/18001转发，scripts/connect_aistudio_a100.sh管理，H20现恢复SSH61229并继续本地8000–8003/8100。前端当前6副本、总24请求/每副本4；默认仍唯一共享池模型。部署验收与26份远端记录及SHA在local_data/aistudio/deploy_qwen35_a100_63180104_20261026_1733/。

A100部署根 `/root/deploy_qwen35_a100_63180104_20261026_1733`，occupancy_control.py start/stop控制本例两卡占卡；Web handoff 的host=a100使用该目录和GPU0/1，包含独立workflow身份验证。NVML显示宿主机PID、/proc显示容器PID，gpu_ownership.json保存模型启动前compute为空及启动后已验证模型进程生命周期、设备FD与NVML PID；任何新未知GPU PID或controller重启都会阻止恢复占卡，需重新核验。H20仍使用原4卡规则。

用户要求停止网页并立即占卡：17:49协作暂停失联的冻结批量，所有记录保留；当前两台六卡占卡均经实查100%。新建前端推理会自动停止对应占卡，结束后按实际任务和两次空闲检查恢复；没有GPT定时监控。批量是否占用某主机按冻结plan.web_pool识别，无法识别时保守阻止所有相关主机恢复。


## 2026-10-27 新8卡L20：workflow_63450194（4小时临时实例）

本次为8张L20 46GB，SSH52103，远端/root/deploy_qwen35_l20_63450194_20261027_0004；模型通过ModelHub41900022/112800061下载到本地/root/models/Qwen3.5-9B，不用OSS或mount。依赖沿用已锁定SGLang0.5.10.post1，LD_LIBRARY_PATH使用/usr/local/cuda/compat:/usr/lib64。8个单卡服务8000–8007，两个parser和262144上下文保留；Mac通过scripts/connect_aistudio_l20.sh转发38000–38007。全部8服务已通过真实文本、Thinking、结构化工具续答、视觉验收。

前端当前为H20四端口＋L20八端口的12副本池，48总在途/每端口4。单条Search请求上限32；独立Search轨迹可通过search_max_active配置并行（默认1，当前案例批量8），共用WebReplicas而不是各自占满一个端口。8×8是搜索算法的候选数/末端采样数，与独立轨迹并发是不同参数。单轨迹会因工具等待和分支同步留下GPU空档，并行独立轨迹用于填补这些空档，不改变评分和选路定义。实例自动释放前原始数据持续写在Mac，不能把临时机器生命周期当作永久服务保证。
