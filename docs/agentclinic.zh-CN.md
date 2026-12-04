# AgentClinic 多轮诊断

AMA 将每个病例导入为一个 `Episode`。医生开局获得有限的就诊信息，可以在同一个诊断评分点前多次问诊和申请检查。NEJM 还支持主动申请原图。病例绑定的工具读取 `agentclinic_roles.jsonl`，并通过工具回复释放证据。运行结束后，评分端从 `targets.jsonl` 读取参考诊断。 [论文图 1 与方法](https://doi.org/10.1038/s41746-026-02674-7)

| AMA 导入器 | 支持的输入 | 固定样本 |
| --- | --- | ---: |
| `agentclinic-medqa` | 作者公开的扩展版 JSONL。 | 10 |
| `agentclinic-nejm` | 作者公开的扩展版 JSONL 和本地 JPEG。图像按上游 ID 匹配并记录 SHA-256。 | 10 |
| `agentclinic-spec` | 从 MedMCQA 重建的 OSCE JSONL，包含病例 ID 和专科。 | 10 |
| `agentclinic-lang` | 从公开 MedQA 重建的七语 OSCE JSONL，包含语言和配对 ID。开发和评测使用不同病例配对。 | 14 |
| `agentclinic-mimiciv` | 从有访问资质的 MIMIC-IV 重建的 OSCE JSONL。转换结果和轨迹留在受限环境。 | 10 |

公开 MedQA 和 NEJM 来自作者仓库的固定版本。倒数三套的样本来自本地重建。对齐论文分数需要作者原始病例及对应协议。 [作者仓库固定版本](https://github.com/SamuelSchmidgall/AgentClinic/tree/b6fbe22300e99a267a7ac94eaa465ab552eef741)

## 导入和执行

文本分支接受 OSCE JSONL。NEJM 额外接收图像目录，图像文件名以 `_上游图像ID.jpg` 结尾，例如 `001_IC20240111.jpg`。

```sh
ama import agentclinic-medqa --source MEDQA_JSONL --out NEW_MEDQA
ama import agentclinic-nejm --source NEJM_JSONL --images NEJM_IMAGES --out NEW_NEJM
ama regression prepare --nas-root LOCAL_DATA_ROOT --benchmark agentclinic-medqa \
  --suite sample --source NEW_MEDQA --source-lock NEW_MEDQA/cohort-lock.json
ama agentclinic NEW_MEDQA --episode agentclinic-medqa-0006 --out NEW_RUN \
  --config MODEL_CONFIG --model DOCTOR --simulator-model SIMULATOR \
  --moderator-model JUDGE --verify-actions
```

多个 `--episode` 可在一次运行中评测多个独立病例。每个病例重新创建工具和消息历史。`--verify-actions` 要求模型先问诊，读取回复后再申请检查。NEJM 的这项检查还要求模型在后续请求中收到原图。报告分别记录分回合完成、实际证据回传和最终诊断。无结果的检查会返回资料不可用，仍可继续下一轮。

模型模拟由 `ama agentclinic` 启用，使用独立语义 Moderator。确定性字段查询可用 `ama run --tools src/ama/importers/agentclinic_tools.py`。两种运行都可以通过 `ama eval RUN_DIR` 获取归一化标签精确匹配。五个分支默认不参与共享回归。当前验证覆盖本地导入、样本预检和执行。 [MedQA Notebook 与六种 Toolbox 条件](agentclinic-medqa.zh-CN.md)

## 固定样本验收

三种医生模型在同一批 44 条公开记录上使用同一套 Qwen3.6 患者、检查模拟器和 Moderator，另用 DGX 上的 Qwen3.6 评测 10 条受限 MIMIC-IV 记录。下表是语义判分，分母包括弃答和无效输出。

| 分支 | Qwen3.6 | GPT-6.2 Sol | GLM-5.3-Flash |
| --- | ---: | ---: | ---: |
| MedQA | 7/10 | 9/10 | 8/10 |
| Spec | 3/10 | 2/10 | 4/10 |
| Lang | 11/14 | 13/14 | 11/14 |
| NEJM | 5/10 | 10/10 | 7/10 |
| 公开合计 | 26/44 | 34/44 | 30/44 |
| MIMIC-IV | 3/10 | — | — |

142 条记录均完成分回合问诊和检查，且均执行标准评分。三组的 NEJM 原图覆盖均为 10/10。MIMIC-IV 有 4/10 同时收到有效的问诊和检查证据。Lang 的 14 条记录来自两个病例，其中一例的部分语言版本在 MRI 文本中直接出现诊断。这组结果适合验收交互路径；评估语言能力需要增加独立病例并复核检查文本。
