# 标准评分复验后的Discovery新测试

2026-10-30，先完成用户要求的[标准 `ama eval` 复验](scorer-verification.zh-CN.md)，再按新的明确指令发起Discovery独立测试。使用原别名 `discovery-deepseek-v4.1-flash-1017`、相同CXR findings100-v1和PathVQA pr100输入／评分锁，并发严格 **1**；用户先前对该外部目的地和固定临床输入的发送授权持续有效。

## 新一轮实际结果

| 范围 | 执行与评分 |
|---|---|
| CXR100 | 402.854秒，4次实际请求；1例完成，1次180.233秒传输超时，1次最终答复缺少文本，1次HTTP429；96例未执行。标准 `ama eval` 退出0并保留100例预期分母。 |
| PathVQA100：binary49／open51 | 首次429后同provider后续任务明确blocked；未发送新请求，两个原有子集均无本轮可比较性能分数。 |
| CDM原open100 interactive | 原始身份产物尚未恢复；未发送未核实重建病例，未生成新子集。 |

这是用户新指令触发的独立测试，**不是自动重试**。每个请求只发送一次，没有重试超时或限流请求；首次429立即停止后续调度，推理和评分临时容器均已删除。请求按并发1串行执行，没有额外请求间隔设置，也没有声称已知provider配额。请求超时180秒、单任务总上限3600秒，所有实际调用均计入预算。

完整子集性能比较仍 **不可用**：本轮CXR只完成1/100，报告 `clinical_scores_valid_for_comparison=false`；不能用部分预测或未执行病例补零的评分声称DeepSeek准确率。三条失败分别属于传输超时、模型响应协议问题、HTTP限流，`invalid_decision` 为0，与医学错误分开。标准评分器可成功输出指标，并不意味着推理覆盖或回归验收通过；总结果仍为 `incomplete / not_passed`。

## 证据与历史

新目录 `local_data/regression-step5/sample-discovery-deepseek-20261030-b` 保留独立JSON、JUnit、摘要、请求与标准评分记录；此前[首次Discovery测试](discovery-execution-audit.zh-CN.md)及其原始报告SHA不变。本轮新增4次调用，加上首轮3次，共7次Discovery实际调用。标准DGX评分复验新增模型调用为0。

两次Discovery均保留独立模型／源码／scope／参数指纹。新测试与DGX的输入锁、评分锁，以及runner、Agent、模型编码、Decision解析器、两个评分器源文件摘要均一致；模型与并发差异明确保留，不能当作同模型PR回归基线。

DGX完整评分仍为CXR100 lightweight case mean0.3294、observation F1 0.3783、ROUGE-L 0.2153；Path binary accuracy9/49、open exact0/51、token F1 0.0130718954。这些标准评分已在独立评分容器中逐字节复现，PathVQA的1条真正引用违规仍保留在[门槛复核](execution-reassessment.zh-CN.md)中。

脱敏机器记录见[新测试审计JSON](discovery-retry-audit.json)。没有复制NAS大数据、删减图像、替换模型、向推理发送评分参考答案、执行full，或更改共享工具／模型部署。
