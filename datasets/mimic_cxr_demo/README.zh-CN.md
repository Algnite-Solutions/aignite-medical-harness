# MIMIC-CXR 任务示例

本目录包含 3 条合成 study、4 张手绘 JPEG 示意图、虚构参考 findings 及完整 AMA
数据文件。`synthetic-002` 包含正位与侧位两个视角。图片明确标注 synthetic，
用于检查软件流程，不是真实 MIMIC-CXR downsample 或临床评测集。

在仓库根目录执行：

```bash
pip install -e '.[mimic-cxr]'
# 使用已有 DGX 配置，需要校园网/VPN。
export DGX_API_KEY=EMPTY
ama chat datasets/mimic_cxr_demo --episode synthetic-001 --model dgx-qwen36
# 双视角示例：--episode synthetic-002
ama run datasets/mimic_cxr_demo --split test --model dgx-qwen36
ama eval /上一步打印的运行目录
```

chat 输入 `/quit` 退出；也可将 `dgx-qwen36` 替换为已配置的其他视觉模型。
参考 findings 仅位于 evaluator-only 的 `targets.jsonl`，复用现有
`mimic_cxr_automedbench_v1` 评分器。示例分数仅用于验证软件流程，构造说明及
图片哈希见 `import_report.json`。

真实数据任务、访问要求及导入方式见 [MIMIC-CXR 数据卡](../mimic_cxr/DATASET_CARD.zh-CN.md)。
