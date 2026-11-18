# MedXpertQA-MM onboarding

本改动验证医学多模态选择问答的数据兼容性，不是完整诊断能力验证，也不是完整复现 AutoMedBench。离线生命周期验证不构成模型能力证据；另有用户授权的固定150题真实实验，见独立实验文档。未做native配对，AMA能力差距未建立，严格复现比率N/A。

## 来源和协议证据

- [官方数据快照](https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA/tree/7e7c465a68eb2b866926bfa59c8c9d17a8daba65)：MM/dev.jsonl 5 题、6 个图片引用（单图4题、双图1题）；MM/test.jsonl 2000题、2852个图片引用，每题图片数分布为 `{1:1581,2:236,3:59,4:22,5:78,6:24}`。全部五选一。图片引用数不等于独立图片内容数。
- [官方代码固定版本](https://github.com/TsinghuaC3I/MedXpertQA/tree/5f1db162d0d2b03d62da2d4fe086076a36105e18)：`eval/config/prompt_templates.py`、`eval/utils.py`、`eval/main.py`、`eval/eval.ipynb`。
- [论文 v3](https://arxiv.org/html/2501.18362v3)：§3.1 报告2005道MM题/2839张图片，和当前数据图片引用数不同，未确认原因；不能用论文数字替代实测。§4.1、§4.2、Table 4 和 Appendix C.2 是评测条件与结果依据。
- [AutoMedBench 当前仓库](https://github.com/AutoMedBench/AutoMedBench/tree/5394fe7aa73e6b5891fe43942c99f4b0c2b50873) 已转为发布说明，不能当作旧执行代码。[历史官方stage_data.py](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff72491df7f8c0279438fcfade9364f9a8b7/eval_vqa/stage_data.py)（commit `5a19ff72491df7f8c0279438fcfade9364f9a8b7`，已由本地来源URL记录确认）表明：按字符串ID排序；dev/test分开；图片经PIL重编码；公开question.json与私有answer.json；固定seed的random.sample选择smoke，再从剩余test选择calibration；选项转大写并strip；multiple_choice限定A–E，比较规范化predicted_label与answer_label，缺失、损坏及placeholder均计错；可选judge不等同于原始准确率。该历史实现的精确发布版本、当前发布包与历史抽样是否相同仍未确认，本改动不声称复现其发布评测。

原始结构是 `id/question/options/label/images/medical_task/body_system/question_type`。
options为保持插入顺序的A–E字典；images是按顺序引用images.zip内文件的列表。
分类元数据仅保存在targets中；label仅供评测。原题不改写，追加完整选项（若来源题目已带选项，不删除原文）。

官方系统提示为医学助手；answer-only提示以`Among A through E, the answer is`结束，默认temperature=0；CoT先要求逐步思考，通常再提取答案。utils会切分trigger、删特定短语、正则提取选项，zero-shot取首个字母；few-shot依trigger情况取首/末字母；QVQ/DeepSeek需notebook特殊处理。
AMA用单轮Decision，不迁移二次CoT追问、few-shot、模型特殊清洗、训练或自动科研执行阶段。图片字节不重编码。

AMA合法answer为仅含choice字段的对象，如`{"choice":"A"}`。评分还单独识别裸字母的内容有效性，但裸字母不算任务格式合规；不从句子提取、不修复回答。内容准确率、合法选项率、完整Decision及任务answer格式合规率分别以所有预期题目为分母；缺失、弃答、无效、接口失败均为0。重复或未知ID/turn明确失败。

| 条件 | 论文/官方 | 本次AMA | 判断 |
|---|---|---|---|
| 模型 | Table 4 GPT-4o；§4.2 `GPT-4o-2024-11-20` | 固定A及多个新模型的test150（见实验文档） | 非同权重复现 |
| 结果 | Table 4 MM Overall 42.80% | 离线结果仅验证流程；真实test150单列 | 不计算严格复现比率 |
| 数据 | MM test，论文的图数与当前快照不同 | 固定当前快照；demo仅dev第1、2、5题 | 范围不同 |
| 输入/评分 | 原题、图片、选项，宽松答案提取，准确率 | 全部图片、原题与选项，结构化answer，精确字母 | 协议不同 |
| 生成 | §4.1与C.2，多种模型有不同提示/轮次 | 固定150题、参数见实验协议 | 不同范围与生成条件 |

## 全新checkout与demo

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[medxpertqa-mm]'
python scripts/medxpertqa_mm_demo.py
# 脚本调用标准 execute 与标准 eval，固定A，不读取target生成答案。
ama eval runs/<上一步的run目录>
```

真实调用使用显式模型配置；本轮用户已授权的test150范围见实验文档。标准入口为：

```sh
ama run datasets/medxpertqa_mm_demo --split dev --model APPROVED_ALIAS --config APPROVED_CONFIG --max-calls 1
ama eval runs/RUN_ID
```

## 授权快照导入、cohort与NAS

2026-11-17 经用户授权登录 Spark（`10.214.105.106`），确认 `/mnt/nas/data` 是 `10.214.105.104:/volume1/data` 的 NFS 挂载。已有 incoming/Automedbench/MedXpertQA-MM 目录为空；已上传本轮校验过的官方公开快照，重新导入并逐项核对cohort source_identity。下列共享数据包已实际准备并验证：

- `/mnt/nas/data/processed/ama-evaluation/medxpertqa-mm/sample/`：100题/157图。
- `/mnt/nas/data/processed/ama-evaluation/medxpertqa-mm/full/`：官方test全部2000题/2852图。

下载方式（只从固定revision读取公开源，不调用模型）：

```sh
mkdir -p "$RAW/MM"
BASE=https://huggingface.co/datasets/TsinghuaC3I/MedXpertQA/resolve/7e7c465a68eb2b866926bfa59c8c9d17a8daba65
curl --fail -L "$BASE/MM/dev.jsonl" -o "$RAW/MM/dev.jsonl"
curl --fail -L "$BASE/MM/test.jsonl" -o "$RAW/MM/test.jsonl"
curl --fail -L "$BASE/images.zip" -o "$RAW/images.zip"
```

下载固定HF revision的`MM/dev.jsonl`、`MM/test.jsonl`和`images.zip`到授权RAW目录，保留原路径；按仓库source lock校验字节。不得把任意快照重新标记成此revision。导入拒绝缺图、损坏图片、错误label、重复ID、摘要漂移和已有输出；临时目录校验完成后原子发布。

```sh
ama import medxpertqa-mm --source "$RAW" --source-lock benchmarks/medxpertqa-mm/source.lock.json --out "$CONVERTED"
python - "$CONVERTED" <<'PY'
import sys
from pathlib import Path
from ama.importers.medxpertqa_mm import freeze_cohort
for suite in ('sample', 'full', 'test200', 'test150'):
    freeze_cohort(Path(sys.argv[1]), Path(sys.argv[1] + '.' + suite + '.lock.json'), suite=suite)
PY
ama regression prepare --benchmark medxpertqa-mm --suite sample --source "$CONVERTED" --source-lock "$CONVERTED.sample.lock.json" --nas-root "$NAS_DATA_ROOT"
ama regression prepare --benchmark medxpertqa-mm --suite full --source "$CONVERTED" --source-lock "$CONVERTED.full.lock.json" --nas-root "$NAS_DATA_ROOT"
ama regression check --config benchmarks/medxpertqa-mm/nas-check.json --nas-root "$NAS_DATA_ROOT" --benchmark medxpertqa-mm --suite sample
```

`nas-check.json`只供显式离线预检，未配置模型或请求预算；不接入真实模型CI，默认执行配置保持关闭。当前main的`check`在缺少execution config时会返回`blocked / execution_config_required`，这不代表数据损坏；输入与评分锁可通过prepare和离线verify_inputs/score_lock独立验证，不为绕过此限制伪造真实执行配置。prepare只投影小元数据，不再次复制源图片。通用cohort schema记录源候选顺序、seed、最终ID及所有输入/评测/图片摘要；sample/test200按SHA256(UTF8("42:"+ID))升序、ID破同值选择；full保留来源test顺序。test200是独立实验cohort，不是官方full或NAS suite。

重建demo：`python scripts/build_medxpertqa_mm_demo.py "$CONVERTED" /new/demo`，拒绝覆盖。

## 实验范围与后续对照

本轮按用户要求实际运行固定test150 AMA baseline，并使用预先定义的固定A基线。每题最多一次请求，输出上限8192 token、超时180秒；失败、空答案及格式错误都保留。端点、实际发送范围、模型返回ID、生成条件和结果见[独立实验文档](medxpertqa-mm-test150.md)。用户明确停止安诊儿，不将其认证失败当作医学能力得分。

native配对和检索实验尚未运行：配对需保持同模型、同题目、同图片、预算和内容评分规则一致；检索另固定库、污染排除规则及无检索对照。两者不包含在本轮授权的baseline请求范围。尚无证据定位AMA是否引入能力差距。

## 本轮实际离线验收

- 官方images.zip SHA-256与HF LFS OID一致：`ca5d539b9ee18861cc73cf1dc249916e3989de6810130ed68975b43809e25500`。
- 完整导入dev5/test2000，2858个不同图片文件名，2818种不同文件字节摘要；这仍不能解释论文2839的统计口径，原因未确认。
- 三题真实demo（4图）经标准runner/eval：固定A准确率0/3、有效答案3/3、任务及AMA严格格式合规3/3；无真实推理证据。
- demo和sample/full/test200锁均从相同快照重新构建，字节完全相同。
- 本机临时准备：`/private/tmp/processed/ama-evaluation/medxpertqa-mm/sample/` 为100题/157图；`.../full/`为2000题/2852图。这些是本机验收产物，**不是NAS上的可用suite**，源数据在`/private/tmp/medxpert-imported`，新checkout按上述命令重建。
- 完整离线测试（含MIME修正）：972 passed、11 skipped；另有干净虚拟环境最小任务依赖安装、demo run/eval及统一import CLI验证。跳过项目包括需显式启用的外部环境测试；未启用真实API测试。
- `scripts/build_medxpertqa_mm_demo.py`仅负责从已验证导入选取小demo；`scripts/medxpertqa_mm_demo.py`仅提供无需端点的标准runner/eval检验。二者不引入独立执行框架。

后续native配对或检索实验需单独确定协议；本轮真实调用范围以固定test150实验文档为准。

### NAS最终验收（2026-11-17）

- 来源快照：`/mnt/nas/data/incoming/Automedbench/MedXpertQA-MM/`，dev/test JSONL与images.zip均匹配已提交source lock。
- AMA完整导入：`/mnt/nas/data/processed/MedXpertQA-MM/mm-7e7c465/`，dev5/test2000；所有图片、题目、目标、指令及元数据摘要与本地审阅锁一致。
- cohort锁：`/mnt/nas/data/processed/MedXpertQA-MM/{source,sample,full,test200}.lock.json`。test200仅为独立实验选择记录，没有运行真实实验。
- sample/full使用标准目录，prepare不复制图片；图片及targets/eval引用上述完整导入目录。
- prepare、load_scope、verify_inputs及score_lock已实际运行，输入和评分资源均验证通过；完成标记存在。标准check的两个suite均为`blocked / execution_config_required`，表示未配置真实执行，不能写作模型回归通过。
- NAS原始回执：`/mnt/nas/data/processed/MedXpertQA-MM/preparation-20261117.json`；仓库副本：`benchmarks/medxpertqa-mm/nas-preparation-20261117.json`，含包题数/图数、输入/评分锁、源zip与准备代码包摘要。模型调用为0。
- Mac本身仍未挂载NAS；本机临时目录只保留为离线验收产物。真实模型CI保持关闭。


## 固定150题实验

2026-11-18 用户授权实际实验并将规模改为150题。`test150.lock.json`是同一SHA256排序的前150题，严格等于既有test200锁的前150个ID；共233张图片，独立于sample/full。完整协议和实际结果见[实验记录](medxpertqa-mm-test150.md)。

真实请求发现来源部分`.jpeg`文件实际为PNG。AMA的`wire_messages`现按PNG/JPEG/GIF/WebP字节签名声明MIME；不修改源文件、不重编码图片，不改变Evidence顺序。此修正也适用于已有NAS包，包本身的来源摘要和题目选择没有改变。已有回答和失败未重发，仅继续从未发送的题目。
