# MedThinkVQA 单图描述质量专家接入（2026-11-04）

本轮替换的是置信度服务与工具定义，不训练Qwen、BERT或预测头。新的9个头来自MedThinkVQA训练集逐图描述与cfuse质量标注；它们不是之前公开QA数据训练的诊断正确性头。

## 调用流程

1. 主Agent只收到病例文字、图片ID及安全的模态／子模态标签，自主选择领域工具。
2. 工具把单张原图送到服务器上的Qwen3.5-9B。使用与训练一致的英文描述prompt、Thinking和采样参数。该阶段只接收原图和模态／子模态；主Agent的query、病史、选项不进入描述模型。query用于记录调用目的，诊断与问题回答由主Agent完成。
3. 原始完整CoT输入冻结bert-base-uncased：510-token分块、步长448、CLS的token数加权均值与最大值拼接，共1536维；不遮答案、不拼最终描述、不输入gold或裁判分数。
4. 按主Agent指定的领域选择冻结头：LayerNorm→Linear(1536,128)→GELU→Dropout→Linear(128,1)→sigmoid。推理时eval模式、无梯度，不额外校准。
5. 返回`answer`／`analysis`（单图描述）、`confidence`及解释信息。主Agent自己判断证据取舍与下一步，没有按分数强制终止、重试或选工具的规则。

`confidence`表示**预期的单图描述质量分（0–1）**，对应cfuse参考图注评分；不等于该病例诊断正确的概率。`confidence_details.target`和system prompt都明确这一点。模态冲突只提示，仍由被选中的头评分；没有实际CoT时返回带原因的null，不编造分数。

## 工具与部署

工具为`ct`、`mri`、`ultrasound`、`xray`、`pathology`、`nuclear_medicine`、`clinical_photo`、`endoscopy`、`postprocessing`，统一后缀`_expert_with_confidence`。每次只接受一个`image_ids`。

两台机器各有一个新服务，远端端口8210；各自共享8000–8003的四个Qwen副本。共享BERT在各机GPU0，极小的9个预测头在CPU上运行。服务按实际请求让占卡让位，完成后交还idle_only守护。

- 当前UI配置：`ama.caption-confidence.json`。
- Mac共享入口：`http://127.0.0.1:18220`，只做HTTP路由，不在Mac加载模型。
- 路由清单：`local_data/aistudio/current_caption_confidence_hosts.json`，校验两机完全相同的encoder／head SHA和冻结manifest，健康检查与请求ID亲和路由。
- 启动：`bash scripts/run_confidence_ui.sh`，默认优先新配置。
- 云端代码、请求、原始响应和完整CoT：`/ossfs/workspace/confidence-artifacts/experiments/live_services/medthink_caption_heads_20261104/<workflow>/`。
- 冻结权重：`/ossfs/workspace/confidence-artifacts/experiments/medthink_official_test_single_image_frozen9_20261104_01/frozen/`。

旧服务和旧配置留作历史／回滚，已经完成的实验与历史会话不改写。新服务使用独立缓存，旧答案不会混入新头的请求记录。

## 验证范围

两机各对9个模态的已有CoT检查在线／离线特征流程，最大预测分差小于6e-8；实际请求逐一检查9个具名端点、原图SHA、头SHA、完整未遮CoT及单图输入。AMA另执行真实Agent→工具→Agent闭环。以上是工程验证，不表示9个头都具有良好的医学泛化能力；模态相关性和误差见独立的官方test报告。

AMA实测闭环共3次主模型响应，调用相同工具2次、实际视觉生成1次（第二次命中缓存），最终准确引用了0.311描述质量分。这次严格“只调用一次”测试因此未通过，原失败记录保留；没有用重抽模型答案的方式刷过测试，也没有给生产Agent增加强制停机规则。当前相关单元／回归检查41项通过，服务输入及完整CoT检查2项通过。
