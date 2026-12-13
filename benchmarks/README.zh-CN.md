# 回归配置示例

[regression.example.json](regression.example.json) 是正式 `ama-regression-site-v1` 启用模板。
`sample` / `full` 为 null 表示阻塞，不回退。默认启用 MIMIC-CDM OpenQA 和 CXR findings100-v1。CDM 使用 `processed/ama_benchmark/mimic_cdm/open_qa/`，详见[导入及回归配置](../docs/ama-evaluation.md#openqa-regression)。

NAS 是数据唯一权威存储。mini 不复制 sample/full 大图像或原始数据，只保存小型 metadata、locks、config 和运行记录。
显式离线 `ama regression prepare` 只生成这些小型产物和 NAS 资源引用；生成的私有 scope.json 填入对应 scope，再显式选择模型与预算。
`inputs.artifact_root` 必须指向 NAS 图像资源根（artifacts），不能指定整个含 targets 的 dataset 根；推理与评分资源分开，check 不读取评分内容。
配置、真实数据路径、锁中的病例ID与运行记录保存在忽略的 local_data，不提交。

完整契约与命令示例见 [阶段2文档](../docs/regression/config-and-input-preflight.zh-CN.md)。
[regression.preparation.example.json](regression.preparation.example.json) 保留旧准备审计草案，仅供历史审计脚本使用。
