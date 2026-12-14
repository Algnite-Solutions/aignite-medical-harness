# 注册、配置与输入预检契约

输入预检只做离线准备和静态检查，不调用模型、状态性工具或远端服务。

**NAS 是数据唯一权威存储。mini 不复制 sample/full 大图像或原始数据。** 本地仅保留小型元数据、锁、配置和运行记录；图片、参考答案、评分规则和工具源数据以受限 NAS 资源引用访问。

## 安装后的入口

```sh
ama regression list
ama regression list --config /path/to/site.json --suite full
ama regression check --config /path/to/site.json --suite sample
ama regression check --config /path/to/site.json --suite full --benchmark pathvqa
ama regression prepare --help
```

命令在标准 `ama` Python 包中实现，不依赖仓库 `scripts/`。预检不加载 `.env`，不读取 API key 的值。
`list` 展示五个注册任务、显式启用状态、所选 suite 是否配置、scorer、视觉 / 工具能力要求及已知工具名，不访问数据集。
默认只启用 MIMIC-CDM OpenQA 和 MIMIC-CXR；PathVQA 及其余任务禁用。增加注册项不会自动启用。

`check` 输出 JSON，固定 `stage=input_preflight`、`acceptance=not_run`、`remote_readiness=not_checked`、`storage_mode=nas_readonly_reference`。
`ready` 只表示输入身份和静态配置通过，不表示参考答案、远端工具、模型能力或运行预算已实测。
禁用任务显示 `disabled`，不触盘、不计入 ready；缺少所选 scope 显示 blocked，sample/full 不回退。
命令正常完成返回0，参数 / 配置 / 数据 / 锁 / 前置缺失返回2；本阶段没有模型运行失败的退出1路径。
报告只包含注册名称、计数和固定类别，不输出病例 ID、观察 / 答案文本、配置值、内部路径或原始异常。

## 站点配置

站点 schema 为 `ama-regression-site-v1`，模板见 [NAS 配置](../../benchmarks/regression.nas.example.json)。配置声明 NAS 根、启用任务及共享 inference；各任务可以显式覆盖推理参数。模型、能力、并发和预算由独立[执行配置](../../benchmarks/regression.execution.example.json)提供，详见[推理配置](inference-and-stage-binding.zh-CN.md)。

未在站点配置中启用的任务不访问数据。未知任务、字段、非法数值及 scorer / view / version 不匹配均报配置错误；`--benchmark` 只筛选任务，不隐式启用。路径相对配置文件目录解析，sample/full 独立绑定范围与锁，缺失时阻塞。

NAS 数据由 prepare 生成分离的输入锁、评分锁和证据文件。check 只读取输入元数据及锁定图像；不读取参考答案、评分规则或工具数据，也不请求模型和远端工具。评分资源不可访问时不能由输入预检推断评分就绪。模型能力、预算和不可变身份属于操作者声明，静态预检不能代替实测容量；仅有模型别名时报告复现限制。

需要工具的任务还要求登记工具数据与索引身份；[远端工具契约](remote-tools.zh-CN.md)提供独立的初始化、登记检查与显式联网 probe。

## 显式离线 prepare

prepare 是有评分数据权限的操作者运行的独立命令，可以读取 targets / eval 规则；不会调用模型、自动抽样、补样或修改源数据。
例如 CXR sample（PathVQA 仅在显式启用时准备）：

```sh
ama regression prepare --benchmark mimic-cxr --suite sample \
  --source /path/to/findings100-v1/dataset \
  --source-lock datasets/mimic_cxr/findings100-v1.lock.json \
  --manifest /path/to/findings100-v1/transfer-manifest.json \
  --out local_data/regression/mimic-cxr/sample
ama regression prepare --benchmark pathvqa --suite sample \
  --source /path/to/pathvqa-task \
  --source-lock datasets/pathvqa/pr100.lock.json \
  --out local_data/regression/pathvqa/sample
```

输出固定分为：

| 资源 | 内容与身份 | check 的权限 |
|---|---|---|
| 本地 `inputs/` | 标准 dataset.json、所选 episodes.jsonl、原始 instructions.txt 与 input-lock.json，不含图片 | 仅读取这些小型输入文件 |
| NAS `artifact_root` | 原有图像资源根；锁只列本scope的被选图像 | 只按清单读取 / hash 被锁定的图像，不递归 hash 或复制其他图像 |
| 本地 `evaluation/` | 仅 scoring-lock.json；其中固定 NAS targets / eval 的身份和所选targets摘要 | check不读取、不 hash、不遍历；仅校验配置中的 digest 字符串格式 |
| NAS评分文件 | scope显式引用 targets_file / rules_file；不复制至mini | check不读取，不校验；只供准备 / 后续评分进程 |
| 本地 `tools/` | 仅CDM病例 / lab mapping的NAS根引用、文件身份和版本描述；不复制源数据 | check不读取、不调用；Spark工具资源由后续阶段管理 |
| 输出根目录 | 私有 scope.json 和最后生成的 prepared.json 完成标记 | 不作为推理挂载的一部分 |

输入锁绑定 benchmark、suite、version、scorer 标识、原 source lock digest、严格有序 episode IDs、逐例预期 turn IDs，以及全部小型输入文件和所选 NAS 图像 SHA256。它不含评分规则、答案或评分内容 hash。
评分锁单独绑定同一 scope、输入锁 digest、targets 和 eval 文件 digest；不得放入推理挂载。
投影后 dataset.json 仅保留所选 suite 的同序 ID 列表；逻辑图像路径继续使用 `artifacts/...`，匹配标准数据协议。部署时只把声明的 NAS 图像资源根以ro挂到容器 `inputs/artifacts`，不把整个含 targets 的 dataset 根挂入推理。
本地Python若没有这个显式artifact挂载，标准runner会报告图像缺失；当前预检不建立挂载、不暗中复制或创建symlink，不能把check通过理解为裸机run的挂载前置已经满足。
评分只挂载所需 NAS 评分文件及小型评分锁；运行入口见[执行评测](execution.zh-CN.md)。

图像只允许模型已支持的 JPEG / PNG / WebP / GIF，逻辑路径须位于 `artifacts/`，物理文件必须留在显式声明的图像资源根内；拒绝绝对路径、路径穿越、符号链接及评分 / 工具保留文件名。
check 只枚举本地inputs元数据目录项，确保没有混入评分 / 工具文件、外来文件或符号链接；显式artifact挂载点按清单校验，不递归扫描全部NAS资源，不读取兄弟评分 / 工具目录。
本地只写小型元数据和锁，文件设为只读；NAS图像 / targets / eval / cases不复制、不hardlink、不symlink，prepare始终只读源资源。输出目录必须新建，不覆盖旧结果；正常异常及 Ctrl-C 会清理未完成输出。
突然断电 / 强制杀进程后，操作者应把缺少 prepared.json 的输出视为未完成并显式清理后重做。

这些是软件预检及资源组织保证。拥有文件所有权的账户仍可修改权限；容器只读最小挂载、进程身份和 OS 访问隔离需要部署方独立验证。

## 固定 sample 与 full 的来源边界

| 任务 / suite | 明确来源与范围 | prepare 的验证方式 |
|---|---|---|
| CDM sample | `open_qa/dataset.json` 的 `splits.sample`，与 Classification 共享 100 个 ID 及顺序，seed 42 | 核验 `benchmark.json` 的可信摘要、样本顺序、四组各 25 例、OpenQA 提示词、逐题答案、工具数据与语义评分配置 |
| CXR sample | findings100-v1，100例 / 164图 | 内置 pin 现有公开锁 digest，复核私有 transfer manifest 和全部文件；不重新解析参考报告 |
| PathVQA sample | pr100，49 binary / 51 open | 内置 pin 现有公开锁 digest，复核原来源、输入、评分身份及冻结500池中的固定100 ID |
| CXR full | findings-test-v1，官方 test 中所有 findings-only 合格 study：2138例 / 3506图；原 test3269例，1131缺 findings被排除 | 需要同级 source-lock.json / transfer-manifest.json，验证无ID过滤、无limit、完整合格范围及全部文件；首次制备新的独立输入 / 评分锁 |
| PathVQA full | revision `7568940e604f3e911441b1f6c7aedb5f1c2866bd` 的完整 test6719题 | source.lock.json 与 import_report revision一致，strict_release=true、无limit、完整split计数；使用test而非automedbench_test_500，首次制备独立锁 |
| CDM full | 尚未确认完整评测协议 / 独立锁 | 明确阻塞，不从源数据的 2,400 例推断，不复用sample |

full 调用同一 prepare 命令并显式指定 `--suite full`，CXR source 指向 findings-test-v1/dataset、source-lock 指向其同级 source-lock.json；PathVQA source 使用同一完整导入目录、source-lock 使用仓库 datasets/pathvqa/source.lock.json。
full 的新锁是对此次已导入完整范围的首次冻结，不是已存在的历史 sample 锁，也不证明重新逐字节核验了原始 raw / Parquet 发行物。
CDM 使用 `processed/ama_benchmark/mimic_cdm/open_qa/` 和同级 `benchmark.json`。`--source-lock-sha256` 指定已核验的清单摘要。准备流程见 [OpenQA 回归](../ama-evaluation.md#openqa-regression)。

ROCOv2 / Symptom2Disease 默认禁用。若站点以后显式启用，prepare 要求经人工审核的 `ama-regression-cohort-v1` source lock，显式包含 benchmark、suite、version、scorer、完整有序 episode_ids；没有自动挑选入口，也没有宣称其 full 协议已经确认。
