# 数据集、suite 与 NAS 目录契约

`src/ama/catalog.py` 是 importer、scorer、工具及 sample/full 声明的共同目录。
benchmark ID 统一使用小写连字符。源数据的 train/test/validation/smoke 是来源 split；
sample/full 是经过审阅、固定 ID 与协议的评测 suite，两者不能互相替代。

准备完成的目录固定为：

```text
<NAS_DATA_ROOT>/processed/ama-evaluation/<benchmark-id>/<sample|full>/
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
| agentclinic-medqa | 第 6–15 例；第 1–5 例用于开发 | 未准备 | 关闭；可显式本地执行 |
| agentclinic-mimiciv | 10，按来源排序 | 未准备 | 关闭；限有资质的本地执行 |
| agentclinic-spec | 10，按来源排序 | 未准备 | 关闭；可显式本地执行 |
| agentclinic-lang | 14，两个完整七语配对 | 未准备 | 关闭；可显式本地执行 |
| agentclinic-nejm | 10，按需释放原图 | 未准备 | 关闭；可显式本地执行 |
| mimic-cdm | 100，四组各 25；interactive | 未准备，未授权扩展到 2400 | 开启，需配置模型及预算 |
| mimic-cxr | findings100-v1，100 / 164 张图 | findings-test-v1，2138 / 3506 张图 | 同上 |
| pathvqa | pr100，49 binary / 51 open | 固定来源 test 6719 | 同上 |
| medagentbench | 原始 SMOKE_IDS 30，十类各 3 的明确例外 | 原始 test 300 | **关闭** |
| medframeqa | 未准备，计划 100 | 指定快照 test 全部，未准备 | 关闭 |
| medxpertqa-mm | 固定100题/157图，已准备 | 官方test 2000题/2852图，已准备 | 关闭 |
| rocov2 | 未准备 | 未准备 | 关闭 |
| symptom2disease | 未准备 | 未准备 | 关闭 |

CDM 当前可用 cohort 的版本是 `reconstructed-open100-interactive-seed42-v1`，
身份为 `reconstructed-from-current-source`，不声称验证了历史原始 open100；原有身份限制保留。
MedAgentBench sample 只选择任务，不缩小患者搜索范围。评分必须消费完整的 patient/case
资源以及真实保存的 `messages.json` 模拟操作日志；这些资源仅在评分阶段进入评分容器。

## 使用

统一入口增加了 `ama import mimic-cdm` 和 `ama import medagentbench`，保留原模块和脚本入口。
导入转换来源，不隐式选择 sample/full。CDM 来源导入仍生成原有 paired views；
open-answer cohort 必须经原有显式构建器形成 interactive 视图后再准备。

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
