# DGX Qwen 当前回归结果

2026-11-02，提交 `07a1e87` 的[真实回归 Check](https://github.com/Algnite-Solutions/aignite-medical-harness/runs/125345532476)完成 CDM interactive 与 CXR findings 各 100 例推理和标准评分。模型为 `dgx-qwen36` / `qwen3.6`，thinking=true、temperature=0、max_tokens=8192，并发 4。此次是首个自动比较基线，没有上一条可比 Check，不展示旧手动实验的变化值。

| 指标 | CDM interactive | CXR findings |
|---|---:|---:|
| 完成病例 | 100/100 | 100/100 |
| 医学成绩 | 自动诊断准确率 85% | case mean 0.2935；observation F1 0.3253；ROUGE-L 0.2191 |
| 平均输入 / 输出 tokens（每次调用） | 5349.90 / 845.81 | 841.83 / 1556.42 |
| length 停止 / 模型调用 | 0/304 | 1/100 |
| 严格格式比例 | 87% | 0% |
| 可解析 Decision 比例 | 100% | 99% |

Check 成功表示推理与评分可靠完成。医学成绩、输出格式与截断独立报告；CXR 的可解析率和截断记录不会因绿色 Check 消失。共享环境提升仍要求单独通过 Decision 契约及发布身份验收。

CDM 使用 `reconstructed-open100-interactive-seed42-v1`，按 seed42 固定四组各 25 例，采用自然 interactive 视图和真实远端病例工具；未确认它与历史原始 open100 逐例一致。CXR 使用固定 `findings100-v1`（100 例、164 张图像），图像来自 NAS observation；该任务没有远端工具调用。

模型服务挂载标识为 Qwen3.6-35B-A3B-FP8，服务别名与挂载名称不能替代权重字节级身份。跨模型、scope、协议、源码或请求配置的成绩不能直接作为同一基线的回归变化。sample/full 各自锁定，full 尚未完成真实全集运行。

逐例预测、工具记录、完整报告及历史实验继续保存在内网，仓库仅保留本页聚合结果。CI 的比较和成功条件见[回归 CI](ci.zh-CN.md)。
