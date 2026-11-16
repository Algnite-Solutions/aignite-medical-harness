# vqa_rad_demo——数据卡

## 来源与许可

来源：https://huggingface.co/datasets/flaviagiammarino/vqa-rad/tree/bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9

许可：HF dataset card: CC0-1.0. AutoMedBench scoring code: non-commercial research only; see docs/licenses/AutoMedBench-LICENSE.txt.

## 研究用途

三条真实 VQA-RAD 样本，用于演示 AMA 图像问答的运行和评分。

## 构造方法

按源顺序取固定 seed-42 test200 子集的前三条，原 test 行号为 0、1、3（从零开始）。每条对应一个 episode 和一个 turn，输入包含图像和问题。问题、参考答案与 PNG 图像字节均原样复制自已准备的数据包。

## 规模

- Episode：3
- Turn：3
- Evidence：6

## 评分与 targets

Scorer：`vqa_rad_automedbench_v1`。Target 记录数：3。

## Artifacts

三张 PNG 图片位于 artifacts/。答案和由答案推导的题型保存在 evaluator-only targets.jsonl。import_report.json 记录来源与选择规则，checksums.json 覆盖除自身以外的所有文件。运行命令见 docs/vqa-rad.md。

## 限制与报告口径

包含两条 yes/no 题和一条开放题。该小型 demo 用于检查数据流和输出格式，模型基准成绩使用固定 test200 子集报告。
