# MedFrameQA 数据卡

本任务是英文单轮多图选择题，每个 question_id 对应一个 episode，turn 为 t1。
原题、选项顺序、image_1…5 的非空图片与编号关联全部保留。图片保留原始
JPEG/PNG/WebP 字节；不拼图、不截断、不重编码。answer 必须为大写选项标签。
公共 Decision v3 协议由运行时提供；任务 instructions 只补充多图选择题规则。

可用[三例真实数据 demo](../datasets/medframeqa_demo/README.md)体验 `ama chat`、`ama run` 和
`ama eval`。三题附带十张原始图像、固定来源和文件摘要。

来源是 SuhaoYu1020/MedFrameQA，数据卡声明 CC BY 4.0、仅 test、2,851 题、六个
Parquet 分片。三例 demo 依据发布方的许可声明提供，并附作者引用和来源。底层教学视频
版权尚未逐帧独立审查。完整真实快照、逐例预测、原始运行日志及私人配置保存在私有目录。

AutoMedBench medframeqa-task 默认从 test 按 seed=42 抽取 500 题并按原行序输出，
图片转 JPEG。它未固定 HF revision，所以历史 staged 的确切集合尚不能证明可重建。
AMA 只迁移问答任务，不迁移五阶段研究流程，也不复用宽松解析或论文模型分数。
完整官方来源链接、固定代码 revision、快照格式与从零复现命令见
[英文数据卡及操作手册](medframeqa.md)。真实快照已在后续 onboarding200 实验中下载并校验；NAS 发布记录见英文卡末尾。catalog 的标准 sample/full
尚未登记已发布 suite 的版本与执行配置，默认关闭真实回归。

数据流：原始 Parquet 与带 revision/摘要的 manifest → import 校验每条记录 →
AMA episodes/targets/私有 provenance → 显式 freeze 固定 suite → prepare 小型输入
投影与评分锁 → 标准 runner 按编号传全部图片 → Decision → 标准 eval scorer。
question_id 通过 SHA-256 形成稳定 episode ID；t1 和 frame_N 在各 episode 内唯一。
来源文件名、源图路径、视频/器官元数据、reasoning_chain 不进入模型输入。
正确答案仅在 targets；源 ID 对应关系仅在私有 provenance。

sample 按原 question_id 的 SHA-256 排序取前 100，不依赖文件行序或随机种子；
full 是所指定快照的全部 test 候选，不能未经验证声称官方 2,851 全量。
锁保存严格有序 ID、来源和所有相关文件摘要，prepare 只消费此锁。

score_medframeqa 接受 histories=，严格标签精确匹配。缺失、无效、冲突提交计零，
分母始终为预期 turn 数；答案有效率、准确率、严格协议合规率分别报告。
无效参考答案直接使评测失败。所有导入坏记录都终止整批并清理临时输出，
成功报告 n_skipped=0，不静默改变候选池。仍需人工审查图片内已有文字的内容风险。

共享评测仍需审阅并冻结 sample/full，并按现有 NAS prepare/check 完成环境验收。


2026-11-04 real snapshot verification (`96083ae9405b2fdb687005c65902f2ee3d7c9f12`): all six shard LFS SHA-256 hashes matched; 2,851 unique IDs. Option counts: 5:76, 6:2724, 7:48, 8:2, 9:1; 43 references are F. AutoMedBench config A–E does not cover the actual release. AMA retains all options and accepts exactly one of each question’s labels; no option truncation or exclusion of F-reference questions. This corrects the earlier configuration-only assumption.

本地真实 onboarding200 已完成四模型200题覆盖与最终评分复核：GLM、Qwen3.8-Flash、DeepSeek、DGX Qwen3.6。
冻结 200 题、675 个不同图片文件；保留 pilot 输出，不自动重试。DGX 首题为非 JSON 输出，
保留为无效答案计零，后续不改 prompt。完整命令、参数差异与来源锁见英文卡 onboarding200 章节。


[四模型最终结果与老师要求的验收判断](medframeqa-onboarding-results.zh-CN.md)：Qwen保留1题重试耗尽的API失败，所有分母均为200；包含论文参考值、可比性边界及多轮/工具任务适配分析。


统一入口为 `bash scripts/run_medframeqa.sh --help`，包含 import、freeze、prepare、run、recover、report。
评分实现位于 `src/ama/medframeqa_score.py`。新运行记录同时覆盖两类 API transport 的代码摘要。
历史实验继续使用原锁和归档实现，新增配置使用新实验目录。

11 月 10 日补测已完成同一批 200 题，DGX 温度 1 为 40/200（20.0%），Sol 温度 1 为
121/200（60.5%）。完整六组结果及格式指标见结果文档。11 月 16 日已将 full2851、sample100
及独立 onboarding200 数据发布到机器的 `/mnt/nas/data/processed`，逐文件摘要校验通过。
远端 AMA 运行前检查仍需补齐 Python 依赖，默认真实模型回归继续关闭。
