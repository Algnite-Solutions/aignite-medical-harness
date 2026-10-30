# 标准 ama eval 评分复验

2026-10-30，按用户要求先验证标准评分，再开始新的Discovery并发1测试。此次使用保留的最终DGX预测，在全新目录中执行两个独立的 `ama eval /runs/<retained-run-id>`；不重新推理，新增模型调用 **0**。

`ama regression run` 已在每个任务推理结束后自动调用标准 `ama eval`，实现位于 `src/ama/regression/execution.py`。本次复验再次走 `ama.cli._eval_run` 和注册评分器，区别于只重分类环境及Decision契约门槛的 `ama regression assess`。

| 固定范围 | 标准评分器 | 实际评分覆盖 | 评分结果 |
|---|---|---:|---|
| CXR findings100-v1 | `mimic_cxr_automedbench_v1` | 100/100 | lightweight backend：observation F1 0.3783；ROUGE-L F1 0.2153；case mean 0.3294 |
| PathVQA pr100 binary | `pathvqa_v1` | 49/49 | accuracy 9/49 = 0.1836734694 |
| PathVQA pr100 open | `pathvqa_v1` | 51/51 | exact match 0；token F1 0.0130718954 |

两个评分容器均退出0；新生成的完整 `metrics.json` 与各自原始指标完全一致。原manifest、decisions、metrics及报告SHA均未改变。评分容器禁网，不注入模型密钥，只有评分阶段挂载按固定输入锁投影的参考答案及评分规则；NAS图像仍只读引用，未复制原始图像。

PathVQA的任务答案有效率为30/100；这与模型Decision信封可解析是不同指标。正确的[验收重评](execution-reassessment.zh-CN.md)仍保留其中1条真实引用违规，不能因评分成功而宣布整个环境回归通过。CXR的81条、PathVQA的1条解析器修复输出仅独立报告，不按严格JSON格式拒绝。

CDM源数据和脚本采样协议已找到，原始open100身份产物仍未恢复；此次没有生成新CDM子集或评分。full独立验收也未由sample替代。

脱敏复验记录和原始／新指标摘要见[评分复验JSON](scorer-verification-audit.json)。私有原始预测、逐病例评分及容器日志保留在独立的 `local_data/regression-step5/scorer-verification-dgx-20261030-a`，本页不发布病例标识或原文。
