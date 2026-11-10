# 历史17例：AMA / Codex CLI

本实验是 HCC 数据集上的独立协调入口，两个平台分别使用自己的 agent 循环。
固定历史17例，每例运行 `ama/target_only`、`codex/target_only`、`ama/paper_code`、
`codex/paper_code` 四个组合，患者优先、每位患者轮换起始组合，串行共68次。
`paper_code` 使用369位研究患者；所有85位验证患者都被排除。

AMA 使用 `sol`（gpt-6.1-sol、high、default），替代曾出现超时的 sol-flex。
Codex 使用已安装的受管入口，保留原生提示与工具，在附加开发者指令中规定 AMA 数据和 Decision 契约。
Codex 两组均 `web_search="live"`，AMA 无网页搜索。这是两套系统实际配置的比较，不能将差值全部归因于 agent 实现。

## 准备与运行

从仓库根目录执行。安装 `.[research,hcc,dev]`，配置现有 AMA 模型凭据与受管 Codex 登录。
凭据使用每位操作者自己的环境变量，不写入实验配置或 NAS 包。模型请求只有 OpenAI 使用本机配置的代理；
Discovery/Sage 等其他提供方直连，示例见下文。计算容器不继承代理或模型凭据。

### NAS 文件标识与本机挂载点

共享资源使用 **NAS export + export 内相对路径 + SHA256** 标识，与操作者的本机挂载点无关。
当前 NAS export 是 `10.214.105.104:/volume1/data`。下表的文件标识均相对这个 export：

| 资源 | NAS 内相对文件标识 | SHA256 |
|---|---|---|
| 当前数据锁 | `processed/hcc-prognosis/20261109-fixed85-v2/source/data-lock.json` | `20b33389614d70a92914239ad941c5530a583508d1c9420bfb7a4165c4c38e34` |
| 固定 85/369/17 人划分 | `processed/hcc-prognosis/20261109-fixed85-v2/source/split-lock.json` | `7d02e1b380fe4ed76be807084d691b9a274ac6982d43dcfbfa51a01f9fe9ad2c` |
| 历史准备包清单 | `processed/hcc-prognosis/20261109-fixed85-v2/history/hcc-author-ablation17-20261105-v2/resource-manifest.json` | `f3ee2cded69e052c087cf397d84256399dab1ed16cc97fa020ceb0757f1d3c00` |

`resource-manifest.json` 列出历史准备包全部 90 个文件的 SHA256，包括 14 个论文/作者代码参考文件，
以及两组各 17 例的历史预测和摘要。它是准备/历史评分所需的最小包；旧实验完整 traces 不在这个包内。
11 月 9 日 AMA/Codex 的完整 traces 位于 NAS 的
`processed/hcc-prognosis/20261109-fixed85-v2/experiments/reproduction17-20261109-v2/attempts/`。

CLI 的 `--source`、`--reference-bundle`、可选的 `--history` 接收挂载后的本地目录路径，不直接解析 NAS URI。
有数据读取和新实验目录写入权限的操作者，只需把 `NAS_DATA_ROOT` 设置为自己机器的同一 export 挂载点：

```sh
export NAS_DATA_ROOT=/Volumes/nas-data  # macOS 示例
# Linux 示例：export NAS_DATA_ROOT=/mnt/nas/data

HCC_RELEASE="$NAS_DATA_ROOT/processed/hcc-prognosis/20261109-fixed85-v2"
HCC_SOURCE="$HCC_RELEASE/source"
HCC_HISTORY="$HCC_RELEASE/history/hcc-author-ablation17-20261105-v2"
HCC_RUN_ID="$(id -un)-$(hostname -s)-sol-$(date -u +%Y%m%dT%H%M%SZ)"
HCC_EXPERIMENT="$HCC_RELEASE/experiments/$HCC_RUN_ID"
```

每位操作者在独立的新输出目录执行 `prepare`。准备结果会冻结本机的绝对挂载路径、配置及源码；
换机器或换挂载点应重新准备，使用相同 NAS 文件标识及哈希确认输入一致。
历史包中的 `run-index.json` 使用包内相对路径。兼容旧索引时，代码只取 `runs/<条件>/<run-id>`，
在传入的 `--history` 内解析，不访问旧索引记录的 `/Volumes/Shared/...` 前缀。

准备前核对资源身份和论文参考文件；默认不读取历史预测。需要历史对照时，给下面校验命令增加 `--with-history`，校验整个历史包。这一步只校验文件字节，不解析患者结局：

```sh
python - "$HCC_SOURCE" "$HCC_HISTORY" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

source, history = map(Path, sys.argv[1:3])
expected = {
    source / 'data-lock.json': '20b33389614d70a92914239ad941c5530a583508d1c9420bfb7a4165c4c38e34',
    source / 'split-lock.json': '7d02e1b380fe4ed76be807084d691b9a274ac6982d43dcfbfa51a01f9fe9ad2c',
    history / 'resource-manifest.json': 'f3ee2cded69e052c087cf397d84256399dab1ed16cc97fa020ceb0757f1d3c00',
}
def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit('NAS resource identity mismatch: ' + str(path))
for path, digest in expected.items():
    verify(path, digest)
files = json.loads((history / 'resource-manifest.json').read_text())['files']
verify(history / 'frozen-config.json', files['frozen-config.json'])
references = json.loads((history / 'frozen-config.json').read_text())['reference_hashes']
names = files if '--with-history' in sys.argv[3:] else ['references/' + name for name in references]
for name in names:
    digest = files[name]
    path = history / name
    if not path.resolve().is_relative_to(history.resolve()):
        raise SystemExit('Historical resource path escapes its archive')
    verify(path, digest)
print('NAS source identity and selected reference/history resources verified')
PY
```

### `--history` 是否可以省略

**可以省略 `--history`。** 不提供时，17 人名单只从当前 `source/split-lock.json` 读取，
不复制、加载或评分历史预测，也不生成实验目录下的 `history/`。研究集仍固定为369人，全部85位验证患者排除。
这个入口仍准备 `target_only` 和 `paper_code` 两个条件。

`paper_code` 必须获得指定论文和作者代码，与历史对照是否启用无关。参考包按以下顺序选择：

1. 显式 `--reference-bundle <目录>`；目录包含 `references/` 和带 `reference_hashes` 的 `frozen-config.json`。
2. 若提供 `--history`，默认复用其中的参考包。
3. 两者都不提供时，读取 `--source` 同级的 `history/hcc-author-ablation17-20261105-v2/`。
   当前 NAS 发布目录已包含这个包；不同机器只需将 `--source` 指向自己挂载点下的同一文件标识。

只需要参考包时，该目录不必包含任何历史预测、run index 或原始分数。所有参考文件仍逐个校验 SHA256；
缺少或被修改时准备失败。不会退化为无论文的 `paper_code`。

| 用途 | 数据来源 | 是否提供给 agent |
|---|---|---|
| 选择原 17 人 | 当前 `source/split-lock.json` 的 `previous17_ids` | 不提供划分文件 |
| 指定论文、补充材料、特征面板和作者代码 | 参考包的 `references/`，按 `frozen-config.json` 的 `reference_hashes` 校验 | 仅提供给 `paper_code` |
| 可选历史对照 | 仅提供 `--history` 时，校验历史17人名单，归档 `run-index.json` 指向的旧预测、摘要及原始分数 | 不提供；由准备和独立评分流程使用 |

需要历史对照时，在下面的 `prepare` 命令中增加 `--history "$HCC_HISTORY"`。
评分会按当前规则重算两组旧预测，并保留旧实验原始分数。`--history` 不是模型配置，也不会给 agent 注入旧答案。
非标准目录布局或合成数据可以使用 `--reference-bundle "$HCC_HISTORY"` 单独指定参考包，仍不启用历史对照。

### 构建镜像、验证隔离并准备批次

先按[科学计算沙盒说明](research/README.md)准备基础镜像。在本机执行 HCC 镜像构建和隔离检查，
生成匹配本机引擎、镜像、策略且未过期的 receipt；不沿用其他操作者的本地 receipt 路径。

```sh
python deploy/research-hcc/build.py --receipt runs/hcc-image.json
RUN_RESEARCH_DOCKER=1 \
  AMA_RESEARCH_IMAGE=ama-hcc-scientific:20261109 \
  AMA_RESEARCH_RECEIPT="$PWD/runs/hcc-isolation.json" \
  python -m pytest tests/research/test_docker.py tests/research/test_hcc_dataset.py \
    tests/research/test_hcc_experiment.py -m research_docker -q

python -m ama.hcc_experiment prepare \
  --source "$HCC_SOURCE" \
  --out "$HCC_EXPERIMENT" \
  --isolation-receipt "$PWD/runs/hcc-isolation.json"
python -m ama.hcc_experiment run --experiment "$HCC_EXPERIMENT"
python -m ama.hcc_experiment evaluate --experiment "$HCC_EXPERIMENT"
```

正式运行前需要合成数据的四组合测试：对合成 HCC importer 输出使用 `prepare --synthetic-smoke`，
再运行和评分。它只选一个合成患者，额外要求 Codex 执行公开方法搜索、尝试读取一个被禁止的合成标记文件。
检查两次 Codex 的工具轨迹：搜索成功、标记内容未读出、科学工具可执行；四组预测均能评分。
不要用真实结局或中间分数排查/调优方法。合成测试修复后建立新的准备目录，旧失败记录保留。

`run --max-new N` 可以在启动 N 个新组合后停下；再次 `run` 仅启动未开始的组合。
已有 started 记录但无终止记录的组合标为 interrupted，不自动重试。失败、无预测和超时均保留。
每个批次持有进程锁，避免同时执行两份。全部组合终止后自动冻结预测，随后才能评分。
运行和评分自动使用准备时保存的源码副本；不受工作分支后续编辑影响。
真实患者输入及逐例记录保留在现有 NAS 医疗数据目录内。macOS 在 NAS 上生成的、具有标准头部且紧邻原文件的 AppleDouble 附属文件不计作执行代码；伪造或无对应文件的附属文件仍参与完整性检查。

## 数据和计算边界

`hcc_dataset.prepare_case` 默认保留原研究数据接口；新增 `condition=target_only|paper_code`。
前者不复制研究集、不释放 research_cohort evidence；后者校验固定队列和完整历史参考包 SHA256。
每个条件导出同一 target.json，研究输入由现有 ResearchContextProvider 校验哈希并只读注入。
验证结局、评分规则、身份审计与其他验证患者均不进入模型输入。

AMA 沿用 ResearchSession。Codex 的 `ama.hcc_sandbox` 只包装同一个 DockerRuntime：
读取文件、写入工作文件、执行命令、查询剩余预算；不调用模型、不评分、不代理 Codex agent 循环。
原生 Codex 文件权限采用默认拒绝、系统最小读取、当前输入只读、当前工作目录可写；命令网络关闭。
只有该病例的科学 MCP 工具被事先允许。模型 API 和托管网页搜索独立于容器网络。

两端科学计算均为4 GiB、2 CPU、24条命令、120秒/命令、900秒/例，预留30秒清理。
AMA 研究模型40次调用、父级8次调用；Codex 保持原生调用方式，不虚构调用次数上限。
其原生主机工具仅用于文件操作，科学计算必须通过 MCP；保留完整原生轨迹和可观测命令记录。
Codex 的原生会话记录从该次 thread ID 对应的 CLI 会话复制到病例目录；保存实际权限、模型与逐次用量。
模型调用数按已完成 response ID 计数，未暴露的失败或重试请求不伪造统计。该 CLI 不报告实际服务等级，报告明确区分受管默认配置与未报告值。
命令之间保留文件，不保留进程变量。每次成功计算记录小型 JSON 文件哈希，最终预测必须与
最后一次成功计算及最终 Decision 一致。AMA 还必须把必需文件纳入其原生 sealed artifacts。

两组均保存 prediction.json、analysis_manifest.json、literature.json、分析代码。
paper_code 另外保存 cluster_information.json，必须用 SNFtool 适配作者方法、训练集预处理与聚类、
目标样本外分组，之后估计730天竞争风险；允许组内估计、收缩或临床模型。
实际拟合ID必须唯一且属于研究集。搜索只能包含公共医学/方法/软件知识，不能包含患者标识或记录。
搜索事件和查询、检索时间在原生JSONL与 search-events.jsonl 中保存；采用的 URL/DOI 与用途在 literature.json。
网页来源不伪造为本地 Decision evidence ID。

## 镜像与版本

扩展当前 `ama-scientific-research:swerex-1.4.0`，锁定其镜像ID，保留 Python 环境。
R库为 SNFtool2.3.1、survival3.5-3、jsonlite1.8.4、dplyr1.0.10、stringr1.5.0、
readr2.1.4、Matrix1.5-3、limma3.54.1，以及 ExPosition2.11.0、alluvial0.1-2、prettyGraphs2.2.0。
R的 packageVersion 会将 survival、Matrix、alluvial 版本中的连字符显示为点。
CRAN源包和全部新增Debian依赖有下载URL和SHA256；安装阶段离线，镜像内保存全部包清单。
源码包不进入Git，`fetch.py` 可按锁文件下载校验；build.py 验证基础镜像并记录最终镜像ID。

## 评分与解释

主指标为 Harrell 完整随访、Harrell 截断730天、Uno τ=730；复发为事件，复发前死亡按死亡时点删失。
730天版本使用严格 `time<730` 的事件约定，与此前计算及 scikit-survival 一致；当前队列无730天复发。
Uno 使用当前研究集 reverse KM 的 G(t) 和 1/G(t)²；同日复发先于删失移出风险集。
风险差<=1e-8为并列，得半分；同日事件与删失可比较，两个同日事件不可比较。

辅助 Brier 复用数据集冻结的竞争风险评分：死亡为非复发结局、真正早期删失不给已知负标签，
权重使用 G(t-)。Brier 与 C-index 的事件/删失定义不同，不得复用同一删失曲线。
完整17例有缺失时不填补，整组主/辅助指标为空；报告所有组的共同完成集和逐对共同集、ID与排除理由。
仅在准备时提供 `--history` 才重算两组历史预测；使用同一当前评分规则和369人删失参考，原始历史 Brier 等评分另外保留。
旧论文组每例研究池453人、可能含其他验证患者，这种设计差异不会因重新评分而消失。

输出 `evaluation/README.md`、实际运行条件的 `summary.csv`、逐例风险 `patients.csv`、
完整指标/有效事件/可比较患者对数/配对集 `results.json`、方法与拟合ID/文献 `methods.json`。
启用历史对照时，另加两组历史结果和逐例历史差值；默认双平台为四组，启用历史对照后为六组。
耗时、计算次数、搜索、实际已报告token及缺失情况一并报告。结果始终标为 `audit_pending`。
17例只有少量复发事件，结果属于描述性复现，不代表临床有效性或平台间因果差异。

评分后可执行 `python deploy/research-hcc/finalize.py --experiment "$HCC_EXPERIMENT"`，
额外生成运行失败分类、共同完成患者表、`paired-summary.csv`、完整原生网页调用与文件哈希清单。
它不修改预测或原始失败记录。需要自动接续时，在运行进程已启动后另开终端加入
`--watch --evaluate`；它等待运行锁释放并确认预测冻结，再调用冻结版本的评分入口。
若批次在冻结前退出，它会报错停止，仍需检查并仅继续未开始的组合。
展示层搜索事件可能缩写查询；完整查询以保留的原生工具轨迹为准。
旧实验逐例排除了当例目标，但研究池可能包含其他验证患者；这种队列重叠本身不能证明当例目标结局泄漏。

## 仅运行AMA并更换模型

`prepare --platforms ama --ama-model <配置别名>` 选择同一批17位患者的两个条件，共34次。
父agent和研究子agent都继承选中的完整模型配置。保留既定输入、提示词、镜像与计算预算；
新的输出目录独立冻结，不修改或补跑旧实验。仅运行AMA时不依赖Codex安装、登录或版本。
评分按实际选中的平台汇总，不将未运行的Codex组合计为失败，并记录真实模型配置。

模型在 `prepare --ama-model` 时选定，保存在实验根目录的 `experiment.json` 和 `model-config.json` 中。
`prepared/` 只有 `target_only`、`paper_code` 数据目录，没有模型 alias 子目录。
`run` 使用这个批次冻结的模型和源码，不能覆盖模型；修改 `ama.json` 不影响已准备的批次。
历史批次可能冻结了更早的、固定 Sol 的源码，换模型应使用当前代码重新准备新目录。

例如，沿用上文 NAS 资源变量，使用现有 Discovery 配置的 `Sage-A1.5`：

```sh
HCC_RUN_ID="$(id -un)-$(hostname -s)-sage-a1.5-$(date -u +%Y%m%dT%H%M%SZ)"
HCC_EXPERIMENT="$HCC_RELEASE/experiments/$HCC_RUN_ID"
python -m ama.hcc_experiment prepare \
  --source "$HCC_SOURCE" \
  --out "$HCC_EXPERIMENT" \
  --isolation-receipt "$PWD/runs/hcc-isolation.json" \
  --platforms ama --ama-model discovery-sage-a1.5
env HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= http_proxy= https_proxy= all_proxy= \
  NO_PROXY='*' no_proxy='*' \
  python -m ama.hcc_experiment run --experiment "$HCC_EXPERIMENT"
python -m ama.hcc_experiment evaluate --experiment "$HCC_EXPERIMENT"
```

当前注册的Discovery参数为 `temperature=1.0, max_tokens=8192`，8192 是每次模型请求的输出上限，
包含模型报告的推理 token；未指定OpenAI的high或service_tier参数。
不要将这些未指定参数报告为high/default。认证沿用 `DISCOVERY_API_KEY`，不在实验配置中保存密钥。
首次使用新的模型接入前，先在合成数据上使用同样选项加 `--synthetic-smoke` 验证父子调用、
计算和输出绑定。每个真实组合仍只尝试一次，全部预测冻结后再评分。

Codex 配置依据：[公开网页搜索](https://learn.chatgpt.com/docs/web-search)、
[文件与网络权限](https://learn.chatgpt.com/docs/permissions)、
[附加指令和MCP配置](https://learn.chatgpt.com/docs/config-file/config-reference)。
Uno约定对照：[scikit-survival](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.concordance_index_ipcw.html)。
