# Qwen CDM100实际评分

2026-10-30，Qwen `dgx-qwen36` 在[明确授权的新重建cohort](cdm-reconstructed-cohort.zh-CN.md)完成 **100/100** interactive病例，并通过标准 `ama eval`／`mimic_cdm_open` 生成评分。这个cohort明确称为 `reconstructed-open100-interactive-seed42-v1`，不声称是已恢复的历史原始open100。

自动诊断分数为 **10/100 = 10%**。只有14例提交字符串形式的 `answer.diagnosis`，其中11例被保守词法映射、10例映射正确，另3例需要盲态临床复核；其余86例该诊断值缺失或null。完整100例始终在分母中。这个分数同时反映任务答案字段缺失，不应解释为经临床专家完整判定的诊断正确率；99例答案为对象，不意味着都有合适的诊断字段。

| 来源组 | 自动映射正确／总数 |
|---|---:|
| appendicitis | 4/25 |
| cholecystitis | 1/25 |
| diverticulitis | 1/25 |
| pancreatitis | 4/25 |

本轮并发16，每turn最多24次模型调用，保留标准Agent自然工具交互。实际102次模型调用、4次工具调用，耗时77.878秒；API错误0，标准评分退出0。全部100个Decision可解析且严格格式合规，summary均存在；引用有效81/100，其余19例仍按真实Decision契约失败记录。**环境检查通过，Decision契约未通过，整体incomplete／not_passed**；医学分数本身不设验收门槛。

本轮没有强制增加工具调用或额外turn，没有用full-info替换interactive，没有重新采样，参考答案仅在独立禁网评分容器挂载。DeepSeek使用同一个新冻结cohort，模型自身8192配置和并发1具有独立指纹，实验仍继续进行。

脱敏机器记录见[Qwen CDM审计JSON](qwen-cdm-audit.json)。原始manifest、逐例预测、工具记录、metrics和容器日志保留在私有独立目录 `local_data/regression-step5/sample-dgx-qwen36-cdm-reconstructed-20261030-a`。
