# 内网回归评测

默认回归使用 DGX Qwen（`dgx-qwen36` / `qwen3.6`），仅启用 MIMIC-CDM interactive 和 MIMIC-CXR findings 各 100 例。PathVQA 保留通用任务注册与显式本地运行支持，不进入内网 CI。新增注册任务不会自动启用。

| 需要做什么 | 文档 |
|---|---|
| 准备 sample/full 输入、评分锁和站点配置 | [配置与输入预检](config-and-input-preflight.zh-CN.md) |
| 配置 thinking、生成参数和 Decision stage | [推理配置与 stage 归属](inference-and-stage-binding.zh-CN.md) |
| 构建双镜像、经 NAS 分发、部署隔离候选 | [容器部署](container-deployment.zh-CN.md) |
| 初始化工具数据、检查工具版本与病例会话 | [远端工具](remote-tools.zh-CN.md) |
| 运行标准 run → eval、设置预算、查看报告 | [执行评测](execution.zh-CN.md) |
| 配置 GitHub 触发、runner 与 Checks | [回归 CI](ci.zh-CN.md) |
| 通过验收后提升共享工具环境 | [共享环境提升](shared-promotion.zh-CN.md) |
| 查看当前 DGX Qwen 的实测结果 | [DGX Qwen 结果](model-alignment-progress.zh-CN.md) |

站点模板见 [NAS 配置](../../benchmarks/regression.nas.example.json)；数据格式见[数据集契约](../dataset-contract.zh-CN.md)。NAS 是数据权威存储；本地只保存小型元数据、锁、配置和独立运行记录。推理只挂输入与已释放图像，评分阶段才获得参考答案。

自动 Checks 以评测是否可靠完成判定成功；医学分数、输出格式、截断和 token 用量单独展示。共享环境提升仍需通过独立 Decision 契约验收，不能仅凭绿色 Check 切换环境。sample/full 独立锁定，缺少 full 配置或实测预算时不回退 sample。

仓库仅保留核心操作说明与当前 DGX Qwen 结果。逐例预测、工具日志、旧实验及详细审计产物保留在内网，不进入公开摘要。
