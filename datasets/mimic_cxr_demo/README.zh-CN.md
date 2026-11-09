# MIMIC-CXR 三例真实数据 demo

来自实验室 NAS 上已准备的 MIMIC-CXR-JPG 2.1.0 AutoMedBench pilot10 包，
包含 3 个真实 study、7 张 JPEG 胸片，各例分别保留 2、3、2 个视角，
以及 evaluator-only 的参考 findings。

按固定源 test 划分的顺序取前三例。图像字节、参考 findings、任务指令和
评分配置保持不变，仅为 episode/evidence ID 及图像文件名设置 demo 别名。
来源哈希和选择规则见 `import_report.json`。

在仓库根目录执行：

```bash
pip install -e '.[mimic-cxr]'
# 使用已有 DGX 配置，需要校园网/VPN。
export DGX_API_KEY=EMPTY
ama chat datasets/mimic_cxr_demo --episode demo-cxr-001 --model dgx-qwen36
ama run datasets/mimic_cxr_demo --split test --model dgx-qwen36
ama eval /上一步打印的运行目录
```

chat 输入 `/quit` 退出。参考 findings 仅位于 evaluator-only 的
`targets.jsonl`，复用 `mimic_cxr_automedbench_v1` 评分器。本包用于小规模
流程演示，全量实验成绩单独报告。

这些受控样本用于私有项目仓库内的授权协作，仍遵循
[PhysioNet 来源访问条款](https://physionet.org/content/mimic-cxr-jpg/2.1.0/)。
完整任务见 [MIMIC-CXR 数据卡](../mimic_cxr/DATASET_CARD.zh-CN.md)。
