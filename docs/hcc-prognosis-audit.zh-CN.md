# HCC 数据集迁移说明

当前维护入口是 [HCC 数据处理与运行指南](hcc-prognosis.md)。

新协议固定 85 例验证患者、369 例有标签研究患者，历史 17 例均包含在验证集中。
数据导入、来源审计、AMA 标准数据集准备、原生 research runtime 及独立 Codex CLI
提示词均在该指南中说明。终点定义与时间单位仍待临床审计。

旧 A/B/C、clinical 模式及专用执行器的实现保留在
`codex/hcc-prognosis-research` 分支；历史实验以归档目录中的 `executed-source`
和冻结配置为准。旧 leave-one-out 分数与新固定研究集分数不可直接等同。
