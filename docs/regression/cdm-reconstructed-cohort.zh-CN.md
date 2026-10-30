# 明确授权的CDM重建cohort

2026-10-30，用户要求继续完成三个benchmark并取得Qwen的CDM分数。既有CDM源数据2400例和 `scripts/run_mimic_ext.sh` 的seed42／四组各25例协议已确认；历史原始open100身份产物仍未找到。依新的明确指令，当前源数据按相同脚本协议选定一次100例，并冻结为 **`reconstructed-open100-interactive-seed42-v1`**，不声称已匹配历史原始cohort。

NAS独立版本目录 `processed/ama-regression-cohorts/cdm-reconstructed-open100-seed42-20261030` 保存benchmark身份、源文件摘要、选择器摘要、Python版本、固定ID、输入／评分／工具锁，以及真实SQLite登记和数据库。选择出的ID与此前只读内存核验完全一致；源interactive和full-info的目标一致，四组各25例。初次后置校验曾因本地预期hash字典的形状比较错误退出，后续只验证已落盘ID并继续登记，没有再次采样。

推理仅使用interactive视图：保留原始HPI、自然单turn和按需工具交互，不增加人为turn，不发送诊断参考答案。标准评分器为 `mimic_cdm_open`。Qwen和Discovery均绑定这一个新输入锁与评分锁，历史identity阻塞继续保留在先前报告中。

真实源数据的lab mapping保留1209行，其中itemid共有1092个不同值（包含空值）；重复组是空编码描述。原CDM适配器本来就忽略空itemid，工具登记校验已与其一致：保留描述行，只有非空编码必须唯一。没有改写NAS源数据或删除临床内容；新测试覆盖空编码兼容及非空重复拒绝。

新的隔离真实候选使用既有校验tools镜像、独立登记和端口18082；就绪校验通过。它不使用先前合成基础设施登记，不切换共享环境，也不重建模型服务。候选初始凭证没有导出；本地生成另一专用凭证，通过SSH标准输入注入这个隔离候选，凭证不进入公开报告。

mini只制备明确列出的少量输入元数据及身份锁；参考答案和工具源仍留NAS。自动审批曾拒绝整个prepared树连同远端token的复制；实际采用上述更窄的NAS投影与本地凭证注入方案，未执行被拒操作。

聚合身份见[CDM冻结审计JSON](cdm-reconstructed-cohort-audit.json)。本文记录cohort和候选准备，不把准备完成当作模型评分或整体回归通过；实际模型运行结果单独登记。

Qwen已完成[CDM100标准评分](qwen-cdm.zh-CN.md)；DeepSeek继续在同一个冻结输入锁上执行。
