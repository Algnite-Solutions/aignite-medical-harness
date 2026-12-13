# SLAKE 英文影像问答接入 AMA

来源：[BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE)，固定版本 `a9083ce6c34ac3ffb17671a605962924d8a8f9e9`，许可 CC BY 4.0。使用时请引用 [SLAKE 作者](https://www.med-vqa.com/slake/)。原始标注与图像压缩包均按固定来源校验。

## 数据与评分

导入器保留英文 train/validation/test：4,919 / 1,053 / 1,061 题；总计 7,033 个单轮 episode、642 张不同图像。每题向模型提供原问题和图像，参考答案只在评测阶段读取。训练集 `slake-train-001622` 原答案为空，评分器会明确拒绝该题。

新导入的数据使用 `open_qa`。参考答案为 Yes/No 的 CLOSED 题用 `classification`，其余题用 `keyword_match`，可通过 `--judge-model MODEL` 增加 `llm_judge`。缺答和失败仍计入对应题型的分母。下方历史结果沿用当时的 `slake_v1` 评分规则。

完整只读数据集在 `/mnt/nas/data/processed/SLAKE/slake-task`。原始数据、参考答案身份和逐题记录留在 NAS 的 incoming 区域；Git 仅包含用于 `ama chat` 的 [4 道 train 小样本](../slake_demo/DATASET_CARD.zh-CN.md)，不包含完整数据集、密钥或逐题运行记录。NAS 的 649 个任务文件与实验读取的本地副本内容摘要一致，另外两份是数据卡。

## 优化后 AMA 的三模型对照

[固定题组](optimized100.lock.json)保存 100 个英文 test 题 ID、源文件及 67 张图像的哈希、优化后字符串答案提示的哈希。题组包含 63 OPEN、37 CLOSED；89 道 vqa、11 道 kvqa；CT 38、X 光 38、MRI 24。提示在验证集选定后，三个模型在相同题目、图像、评分器下各调用 AMA 一次，不用工具；temperature 0、max_tokens 8192。

| 模型 | Exact match | 有效答案 | OPEN token F1 |
|---|---:|---:|---:|
| DGX Qwen3.6-35B-A3B | 69/100 | 100/100 | 0.6341 |
| DeepSeek V4 Flash (`deepseek-flash`) | 56/100 | 100/100 | 0.5460 |
| GLM-5.3-Flash (`glm-5.3-flash`) | 59/100 | 99/100 | 0.5397 |

GLM 有一题请求返回 HTTP 500，仍留在 100 题分母中。[baseline.json](baseline.json) 保存完整汇总、题组与提示身份；[models.json](models.json) 对应这三个模型，只含密钥环境变量名。Qwen 服务端权重哈希未核实，各平台推理设置也不完全一致。实验产生于主线 `2d6245d` 的输出协议更新之前；提示与评分规则已锁定，但未在新版代码上重新生成回复。

论文的模型、训练、完整评测题组与评分流程不同，因此严格论文复现率为 N/A，详见[复现评估](reproduction.md)。本任务评测医学影像问答，不代表完整诊断智能体能力。运行方式见[英文数据卡](README.md)，来源与 NAS 发布核验见 [validation.json](validation.json)。
