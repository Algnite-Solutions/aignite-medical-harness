# 原验收要求复核：解析修复、Decision契约与CDM脚本路径

日期：2026-10-30。完整机器记录见[复核JSON](execution-reassessment.json)。此前把严格JSON合规率误设成了硬门槛，现按原要求纠正；原始推理、评分和旧报告全部保留，本次**新增模型调用0**，医学分数没有改变。

## 正确的验收分类

环境必须满足身份 / 锁、完整病例与turn覆盖、API / 预算 / 工具 / 清理、调用数和标准评分等检查。
同时必须有可解析且结构有效的Decision、合法已释放引用，以及要求的解释摘要；缺失turn、不可解析输出、伪造 / 未释放引用和真实引用缺失仍会失败。
已有解析器能修复的JSON包装 / 严格格式差异另计；合法abstention遵守 `answer=null,citations=[]` 原规则。
任务答案格式和医学分数独立报告，不能把医学错误或文本差异直接当环境故障，也不为提高分数解包不受原评分器支持的答案对象。

| 任务 | 环境 | Decision / 引用契约 | 严格格式与修复 | 当前验收 |
|---|---|---|---|---|
| CXR findings100-v1 | passed，100条、100调用、API错误0 | 100条可解析、引用及摘要有效 | 严格19、解析修复81 | passed |
| PathVQA pr100 | passed，100条、100调用、API错误0 | 95条显式有效引用、4条合法abstention、1条非abstention缺失引用 | 严格99、解析修复1 | failed：保留这1条真实契约违规 |
| CDM open100 interactive | 原历史身份产物未恢复 | 未运行 | — | blocked |

整套仍incomplete，不能因重分类而把CDM缺失或PathVQA真实引用违规变成绿灯。
CXR轻量case mean仍为0.3294；PathVQA binary仍为9/49、open exact仍0/51、open token F1仍0.0130719。医学错误只报告，不改变上面的环境结论。

```sh
ama regression assess --config /private/original-site.json \
  --report /private/original-run/report.json --output /private/new-assessment
```

该命令不加载密钥、不访问模型或工具、不重跑推理 / 评分；核对原输入 / 评分锁、模型身份和实际记录，按新输出目录写复核JSON/JUnit/摘要。
它分别记录原推理源码身份、新验收策略SHA、新复核代码SHA和消耗的manifest / decisions / diagnostics / metrics摘要，不能冒充新一次模型运行或同版本独立重跑。

## 脚本已经明确CDM协议

本检出存在的是 [`scripts/run_mimic_ext.sh`](../../scripts/run_mimic_ext.sh)。它明确：

- 默认cohort目录 `runs/mimic-cdm-open-v1-100-seed42`，默认运行目录 `runs/mimic-cdm-open-v1-100-live`。
- `BENCHMARK_DIR` / `RUNS_DIR`可覆盖；输入来自 `MIMIC_PROCESSED_DIR` 或 `AMA_DATA_PATH/processed/mimic-iv-ext-clinical-decision-making`。
- 调用已有benchmark importer，协议 `mimic_cdm_open_v1`、四组各25例、seed42、无排除；本回归选择interactive视图。

因此协议并不未定义。NAS interactive和full-info源视图各2,400例，工具源可读；full-info是证据视图，不自动等于回归full范围。
在当前授权账户可读的脚本默认路径、现有检出 / worktree位置及来源目录，未恢复原benchmark或历史run manifest；另一实验账户目录不可读，未绕过权限。NAS incoming进一步查找超时，不能据此声称原产物不存在。

为核对可重复构造条件，使用同一现有selector在内存计算了当前来源的seed42身份预测：100条、四组各25；两源视图targets一致，选中100条的HPI与cases及两视图初始证据一致。
该私有身份明确标为**reconstructed_not_verified_against_original_artifact**，未创建新benchmark目录、未用它冒充历史原open100、未启动CDM推理。
接下来仍需原历史cohort / run记录来核对身份，或由用户明确接受“按既定脚本重建”的来源身份。

保留各数据集原生交互：CDM使用原有初始turn及工具；CXR / PathVQA保留其原有图像问题turn，不人为添加turn或扩大任务视图。
