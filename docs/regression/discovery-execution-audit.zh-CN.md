# Discovery DeepSeek并发1评测与子集比较

日期：2026-10-30。用户明确批准相同固定sample输入发送至Discovery外部服务，使用已有别名 `discovery-deepseek-v4.1-flash-1017`、实际请求ID `deepseek-v4.1-flash-1017`，并发严格为1。
完整脱敏记录见[Discovery审计JSON](discovery-execution-audit.json)与[子集比较JSON](model-subset-comparison.json)。没有替换为MedAI或官方端点，没有删图，没有发送评分参考答案。

## 实际结果

CXR100在133.148秒内发起3次模型调用：1条完成，1条模型响应没有文本形式的最终答复，1次HTTP429；随后停止新病例调度，保留100个预期turn，其中97个未执行。
前一条响应问题记录为 `api_error / final reply must contain text`，不是医学错误，也不是Decision解析器失败；本轮 `invalid_decision` 为0。
429后没有重试，PathVQA同provider的后续调度明确blocked。CDM未恢复原身份，也未发送重建预测中的病例文本。

因此本轮 **incomplete / not_passed**；不能把1条结果或缺失项补零得到的分数当作完整100例的DeepSeek性能。
报告明确标记 `clinical_scores_valid_for_comparison=false`。记录保留模型自身输出、响应故障、HTTP限流和未执行病例的不同分母，未将它们混成医学准确率问题。
新增实际Discovery模型调用3次，之后的诊断复核调用0次；没有循环尝试、更换模型或静默恢复。

## 同一固定子集上的并列信息

| 子集 | DGX Qwen36已完成信息 | Discovery DeepSeek |
|---|---|---|
| CXR findings100-v1，100例 | 100/100；轻量case mean0.3294、observation F1 0.3783、ROUGE-L 0.2153 | 仅1条完成，3次调用后限流；无完整子集可比较分数 |
| PathVQA binary，49题 | accuracy9/49＝18.37% | 未执行：provider限流阻塞 |
| PathVQA open，51题 | exact0/51；token F1 0.0130719 | 未执行：provider限流阻塞 |
| CDM原open100 interactive | 历史身份产物未恢复 | 同样阻塞，未用源2400或未核实重建身份替代 |

没有人为创建CXR切片，也没有把不同模型的分数当作同模型的历史PR回归。
已验证两模型配置指向相同的输入锁与评分锁；标准runner、Agent、模型编码、Decision解析器和两个评分器文件摘要一致。
不同模型、并发和编排版本仍各有独立指纹；DGX的[正确门槛复核](execution-reassessment.zh-CN.md)保留真实引用违规，Discovery则尚无完整的同模型固定子集基线。

后续PR报告可直接消费各模型独立的JSON/JUnit/摘要及上述原有子集指标。本次Discovery必须先解决实际观测到的provider限流 / 响应问题，才有完整子集性能可比较；当前没有把这次不完整运行称为成功基线。

最终398个离线测试通过（6.00秒），覆盖严格格式非门槛、合法abstention、真正不可解析Decision / 引用违规仍失败、首次429停止调度且不重试、未执行分母保留和零调用重评。
所有原始模型输出、病例标识、密钥和详细日志仍保留在内网私有目录；本页只列聚合信息。

之后用户明确要求先核验ama eval、再测试DeepSeek，已另存[独立新测试](discovery-retry.zh-CN.md)及其审计，保留本次历史记录不变。
