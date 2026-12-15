# 数据集、suite 与 NAS 目录契约

`src/ama/catalog.py` 是 importer、scorer、工具及 sample/full 声明的共同目录。
benchmark ID 统一使用小写连字符。源数据的 train/test/validation/smoke 是来源 split；
sample/full 是经过审阅、固定 ID 与协议的评测 suite，两者不能互相替代。

MIMIC-CDM 的源任务目录为 `processed/ama_benchmark/mimic_cdm/`。导入器直接生成
`classification/` 和 `open_qa/`。原 `processed/mimic-iv-ext-clinical-decision-making/`
已弃用，保留用于查阅历史记录。

回归输入单独存放。CDM 使用 `processed/ama_benchmark/regression/mimic-cdm/open_qa/sample/`，
其余任务沿用下面的目录结构。

```text
<NAS_DATA_ROOT>/processed/ama_benchmark/regression/<benchmark-id>/<sample|full>/
  manifest.json
  prepared.json
  inputs/       # 可见的 Episode/Turn/Evidence、instructions 与 input-lock
  evaluation/   # scoring-lock；targets/eval 仍引用原 NAS 文件
  tools/        # 仅需要工具时存在；全量资源的摘要和引用
```

不增加 release 层或发布命令。准备只写小型投影元数据，不复制、移动或重命名图像、
原始数据、targets 或工具数据库。`manifest.json` 中所有资源路径相对于配置的 NAS root；
Mac 可使用 `/Volumes/nas-data`，Spark 可使用 `/mnt/nas/data`。旧配置、任意 `--out`
准备方式、旧 manifest 和已保存结果仍有效，不回写历史记录。

| benchmark | sample | full | 默认执行 |
|---|---|---|---|
| mimic-cdm | OpenQA 100，四组各 25 | 未启用 2,400 例全量回归 | 开启，需配置模型及预算 |
| mimic-cxr | findings100-v1，100 / 164 张图 | findings-test-v1，2138 / 3506 张图 | 同上 |
| pathvqa | pr100，49 binary / 51 open | 固定来源 test 6719 | 同上 |
| medagentbench | 原始 SMOKE_IDS 30，十类各 3 的明确例外 | 原始 test 300 | **关闭** |
| rocov2 | 未准备 | 未准备 | 关闭 |
| symptom2disease | 未准备 | 未准备 | 关闭 |

CDM 样本版本为 `open-qa-primary-100-seed42-v2`。全量导入时按 seed 42 从每组抽取 25 例，
将同一批有序 ID 写入两个任务的 `dataset.json` 和 `benchmark.json`。
`ama run --split sample` 使用这 100 例，`--split all` 使用全部 2,400 例。
回归准备直接读取 `open_qa/dataset.json` 的 `splits.sample`，核对 ID 和顺序后写入输入锁。
回归固定使用 Qwen3.6 和 `diagnosis` rubric 评估主诊断，推理摘要仅用于澄清回答。
单次 `ama eval` 可通过 `answer.judge_model` 切换到 MedVAL-4B，两台模型共用同一份评分指令。
Classification 使用四分类标签。OpenQA 从出院诊断中提取主诊断，并在评分侧保留
原文、粗分类和复核标记。回归准备核验主诊断和复核标记，按粗分类检查样本分布。
旧版 `open-qa-100-seed42-v1` 只使用粗分类参考，两个版本的结果应分开报告。
MedAgentBench sample 只选择任务，不缩小患者搜索范围。评分必须消费完整的 patient/case
资源以及真实保存的 `messages.json` 模拟操作日志；这些资源仅在评分阶段进入评分容器。

## 使用

统一入口增加了 `ama import mimic-cdm` 和 `ama import medagentbench`，保留原模块和脚本入口。
`ama import mimic-cdm` 默认导入所有病例。回归准备读取 `open_qa/` 和已核验的
`benchmark.json`，命令见 [OpenQA 回归](ama-evaluation.md#openqa-regression)。

```sh
ama regression prepare --nas-root "$NAS_DATA_ROOT" \
  --benchmark pathvqa --suite sample \
  --source "$PATHVQA_SOURCE" --source-lock "$PATHVQA_COHORT_LOCK"
ama regression check --config benchmarks/regression.nas.example.json \
  --nas-root "$NAS_DATA_ROOT" --benchmark pathvqa --suite sample
```

CXR 另外提供 `--manifest` 原有 transfer manifest；CDM 提供经过审阅的
`--source-lock-sha256`，保持既有协议和身份摘要核验。MedAgentBench 使用
`ama-regression-cohort-v1` 来源锁，包含 benchmark、suite、version、scorer 与 episode_ids；
sample 必须逐项匹配原始 SMOKE_IDS，full 必须是源 test 300、十类各 30。

准备拒绝已有目录、来源/输出重叠、NAS root 外的资源及无效目标；验证所有输入、目标和评分资源后，
最后写入完成标记。标准 check/run 只读取有完整标记并匹配 manifest 摘要的 suite，
不以 sample 代替 full。check 是输入预检，不读取评分目标；未提供模型/预算时会显示
`input_status=verified` 和相应执行配置 blocker，不表示已运行或通过模型回归。
run 继续使用显式 execution config，验证评分锁后再执行独立评分，并记录输入、评分及执行身份指纹。
关闭的 benchmark 不访问 NAS、模型或工具服务。

## 新增 importer 的合入要求

1. 在共同 catalog 声明规范 ID、importer、现有 scorer、两个 suite 的版本/数量或未准备状态；
   非 100 的 sample 必须给出明确例外说明，需要工具时声明工具入口及资源文件。
2. 通过共同 importer 注册及 AMA 输出校验；使用共同 prepare/layout，不另写一套 suite 目录。
   保留来源自然的 turns、images 和 tools；targets/eval 不进入 inputs。
3. 在 `tests/dataset_contract_fixtures.py` 提供合成来源 fixture。catalog、CLI 和 fixture 的集合
   必须一致，新增 importer 没有 fixture 会令 CI 失败。生命周期测试真实执行导入 → 准备 →
   check → fake model run → 标准 eval，并比较投影前后分数；有操作工具的 scorer 必须使用日志。
4. CI 的 **AMA tests** 运行全部确定性测试及安装后 CLI 检查，无真实密钥、NAS 或模型调用。
   目录越界、缺失完成标记、覆盖、摘要漂移、混入 targets、suite 替代及默认启用均受测试约束。
   是否强制该检查阻止合并仍由 GitHub branch protection/ruleset 决定，添加 workflow 本身不构成强制门禁。

2026-10-30 实际核验：上述七个可用 suite 已在 NAS 简单目录准备并验证；既有五个 scope 的
input/scoring lock 摘要均未改变。CXR、PathVQA、CDM 的既有各 100 例保存预测经标准 eval
重放，完整评分结果逐项一致，新增模型调用为零。直接在 Spark 写 NAS，避免 macOS SMB
产生的 `._` sidecar；关闭的 benchmark 仍不访问资源。GitHub main 的现有保护已只读确认：
要求 **AMA tests**、strict status checks 及 admin enforcement，无需修改分支策略。
