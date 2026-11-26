# PMC-VQA 接入与复现

本任务给模型一张完整论文图、一段英文题干和四个有序选项。每题独立运行一次，按选项字母计分。首轮使用 **AMA test200**。范围是 AutoMedBench 第 7 项 `vqa-pmc-vqa-task` 的数据与单轮任务。AutoMedBench Lite/Standard 的候选模型训练、S1–S5 流程和综合分另行评测。

## 来源与队列

| 来源 | 已核实的范围与规模 |
|---|---|
| 原论文 | 作者从 50,000 道测试题中人工核验 2,000 道。逐行对照固定版 `test_clean.csv`，全部 2,000 道均唯一匹配回 `test.csv` 的八个源字段。 |
| AutoMedBench Full release | 任务配置明确指定官方 revision `b56ae594f794867893143b337b4118a835794647` 的 `test_clean` 和 A–D。配置标为 `sample_manifest_status: unresolved`，loader 接受外部 ID 文件。发布目录摘要未给出实际运行的逐题清单。 |
| AMA 完整导入 | 2,000 题、1,440 个不同原始图名及图像 SHA、1,145 个 PMCID；文本审计后 2,000 题均可导入。图片使用 v1 `images.zip`，保留复合图所有 panel。 |
| AMA test200 | 200 题、192 张不同图、188 篇文章。先进行下述审计，再按 SHA256(UTF8("42:"+AMA_ID)) 升序取前 200，ID 打破平局；按题抽样，同一张图可对应多题。 |

官方 CSV 没有 question ID。AMA ID 为 `pmc-vqa-test-clean-` 加六位、从 1 起算的数据行号。provenance 保留行指纹、PMCID、图号、文件名、图片 SHA、文章链接及授权记录。冻结清单保存有序 ID、源行和输入/评分摘要。重放会检查候选资格、顺序和内容。来源 SHA、上游整包 LFS OID 和本地实际核验的逐图 SHA 都列在仓库锁文件中。[原论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11663219/) · [固定版任务包](https://huggingface.co/datasets/MitakaKuma/AutoMedBench-Full-release/blob/f894057807cc334421784e702ead2c1883583e1b/tasks/vqa/vqa-pmc-vqa-task.tar.gz) · [发布目录记录](https://huggingface.co/datasets/MitakaKuma/AutoMedBench-Full-release/blob/f894057807cc334421784e702ead2c1883583e1b/manifests/dataset_resolution.csv) · [官方数据卡](https://huggingface.co/datasets/RadGenome/PMC-VQA/blob/b56ae594f794867893143b337b4118a835794647/README.md) · [来源锁](../benchmarks/pmc-vqa/source.lock.json) · [冻结清单](../benchmarks/pmc-vqa/test200.lock.json)

## 输入、泄漏与授权

`ama import pmc-vqa` 验证来源、解码图像、清理字段，然后原子发布标准 AMA 数据集。runner 读取 episodes、instructions 和 artifacts；评测器从 targets 取得参考标签和答案文本。图像按原字节保存，后缀与实际 MIME 对应。题干和四列选项只去首尾空白、统一显示一次原有选项前缀。冻结前的核验逐题将可见内容与 CSV 对照，并比对源图与导出文件的字节摘要。字段隔离在 runner 及发送给端点的消息上实现。

- **文本。** 全 split 扫描 2,000 个题干和 8,000 个选项，显式正确标记命中 0。每行的 Answer 和 Answer_label 均只用于评测，固定 CSV 没有解释或图注列。导入时仅允许去掉与 gold 一致且位于选项末尾的显式标记；标记冲突、重复正确选项、题干嵌入答案声明等歧义逐题排除。普通 `test.csv` 的两处 `(Correct)` 都与权威字母冲突。另有 9 题题干包含正确选项的文字，其中 8 题枚举候选，一题的单字母选项命中冠词；第 875 行的 B/D 干扰项相同，正确项 C 唯一。均保留并写入私有 import report。[固定版评测 CSV](https://huggingface.co/datasets/RadGenome/PMC-VQA/blob/b56ae594f794867893143b337b4118a835794647/test_clean.csv)
- **图像。** 冻结前按题查看了 92 题、90 张不同的实际原图，覆盖命名 panel、图表和候补题及 demo。9 题的印刷文字直接提示正确选项，另有 2 题缺指定 panel、1 题缺所指箭头、1 题把列错指为行。13 题排除，其中 2 题位于候补序列；初选 200 题实际替换 11 题。最终队列中有 71 题经过这次视觉抽查。审计清单逐项记录排除与原因，保留普通箭头、比例尺和需读图解释的发现。原始标注均留在完整导入；抽查不能证明其余图片没有泄漏，也没有逐题复核医学金标。[视觉审计](../benchmarks/pmc-vqa/visual-audit.json)
- **许可。** 固定 OA 清单中 1,145 篇全部匹配，1,142 篇标为 CC BY、3 篇标为 CC0。逐文章标签与逐图授权分别记录。真实 demo 是第 36 行，对应 Messaoudi 等人论文图 2，含 (a)/(b) 两幅组织切片，文章明确 CC BY 4.0，原图无单独第三方署名。QA 来源声明 CC BY-SA，作者未指定版本；demo 保留此声明、全体署名和格式处理说明。完整原始输入、逐题记录和运行结果保存在私有数据区。[图 2 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC8416393/#fig2) · [Demo 署名与权利依据](../datasets/pmc_vqa_demo/attribution.json) · [逐文章索引](../benchmarks/pmc-vqa/article-licenses.json)

## 评分与实际结果

主指标是固定 200 题选项准确率。Decision 中的 `{"choice":"B"}` 或独立字符串答案 `"B"` 可计内容分；同时满足严格 Decision v3 包络和单键 choice 对象才计 AMA 格式合规。自由文本猜测、非法字母、未返回和执行失败均计错。有效答案率与格式合规率也以全 200 为分母。执行失败数含 API 错误、中断及未执行，返回后 `invalid_decision` 单列。评测核对运行的有序 ID、全部预期 turn、输入/评分摘要、使用的提示和单调用配置。

上游多选 scorer 以整个指定 ID 列表为分母，比较 `predicted_label` 与私有 `answer_label`，缺失、不可解析、占位输出记零。通用 normalizer 能从标签字段取独立 A–E；上游另查 `predicted_answer` 与选项文本，AMA 使用 A–D 和自身的 Decision 合规率。这些协议对应的有效答案率和格式统计应分别解读。[发布版 scorer、normalizer 和格式检查器](https://huggingface.co/datasets/MitakaKuma/AutoMedBench-Full-release/blob/f894057807cc334421784e702ead2c1883583e1b/tasks/vqa/vqa-pmc-vqa-task.tar.gz)

| 已运行的条件 | 正确 | 有效答案 | AMA 格式合规 | 执行失败 |
|---|---:|---:|---:|---:|
| 本地固定选 A，经标准 runner/eval，外部请求 0 | 34/200（17%） | 200/200 | 200/200 | 0 |
| GLM Coding · `glm-5.3-flash`，每题请求一次 | 119/200（59.5%） | 168/200（84.0%） | 43/200（21.5%） | 0 |
| OpenAI · `gpt-6.2-sol` | **146/200（73.0%）** | 199/200（99.5%） | 199/200（99.5%） | 1 |
| Discovery · `Agents-A1` | 114/200（57.0%） | 187/200（93.5%） | 119/200（59.5%） | 0 |
| Discovery · `deepseek-v4.1-flash-1017` | 115/200（57.5%） | 191/200（95.5%） | 190/200（95.0%） | 9 |
| Discovery · `Sage-A1.5` | 88/200（44.0%） | 139/200（69.5%） | 51/200（25.5%） | 0 |

本轮六个候选模型中，`gpt-6.2-sol`、`Agents-A1`、`Sage-A1.5` 首次读对六位数字。DeepSeek 在文字中两次写出同一正确数字，未通过单次匹配规则，随后依次读对四个色块。`Atria-Dawn` 和 Discovery `glm-5.3` 对数字图和色块图都回复无法看到附件，仅有合成探针记录。表中的 `glm-5.3-flash` 来自单独运行的智谱 Coding 端点。[六个候选的模型配置](../benchmarks/pmc-vqa/multimodel.models.json)

通过读图检查的四个模型各对相同的 200 题尝试一次。四组均已从原生档案复核，并以固定 CSV 的 `Answer_label` 独立核对正确题数。GPT 有 1 题连接错误，无法确认端点收到请求。DeepSeek 有 9 题达到长度上限、未返回最终正文，均计执行失败。每一份可核实回包所报告的模型 ID 均与请求 ID 一致。原始回复与调用记录保存在私有目录 `local_data/pmc-vqa/multimodel-20261126/`，实际评测原图保存在同级目录 `test200/artifacts/`。仓库汇总记录各模型首次两题、发送与响应证据、终止原因、解析格式及重评分指标。[多模型实测结果](../benchmarks/pmc-vqa/multimodel.results.json)

2026-11-26（北京时间），授权端点 `https://open.bigmodel.cn/api/coding/paas/v4/chat/completions` 为全部 200 道固定题各返回一次响应，返回模型 ID 均为 `glm-5.3-flash`。采样温度 0、输出上限 8,192 token、超时 180 秒、并发 2。使用源代码提交 `39ac54f` 和本页的固定清单。用官方 CSV 的 `Answer_label` 独立复算了准确率、有效答案率及严格格式率，并从请求和回答日志逐题核对了去重及全队列覆盖。[模型配置](../benchmarks/pmc-vqa/baseline.models.json) · [实验记录](../benchmarks/pmc-vqa/results.json)

119 题选对，49 题有有效选项但选错。另有 31 份回复无法解析为 Decision，其中服务端对 10 份标记 `length`、21 份标记 `stop`；还有 1 份已解析的 Decision 把 choice 对象再次编码成字符串，选项无效。这 32 题均保留在分母。严格格式合规要求外层 Decision 和内层 choice 对象同时符合协议。

队列外的三题小批各请求一次，均收到 HTTP 429。服务端错误码 1308 表示 5 小时配额已用尽。00:38:24 配额重置后，合成图读数成功，随即以固定队列前两题再次检查真实输入，2/2 返回有效选项；这两份首次回答直接计入基线。剩余 198 题沿用相同模型、参数、输入和提示。两段原始运行分别保存，并基于逐题日志合并评分。3 个队列外 HTTP 429 单独记录。

## 从快照到评测

以下在此分支根目录运行。设置 `PRIVATE` 指向已有私有工作目录。导入、demo 导出、队列导出都需要新的输出目录；重放已有来源时，fetch 会校验已有字节，仅补齐缺图。Python 3.11+。

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[pmc-vqa]'
export PYTHON_BIN=python
export PRIVATE="${PMC_VQA_PRIVATE:-$PWD/local_data/pmc-vqa}"
mkdir -p "$PRIVATE"
export RAW="$PRIVATE/raw" FULL="$PRIVATE/full" COHORT="$PRIVATE/test200"
VQA=scripts/run_pmc_vqa.sh

python scripts/fetch_pmc_vqa.py --raw-dir "$RAW"
OUT="$FULL" bash "$VQA" import
DATASET="$FULL" bash "$VQA" verify
bash "$VQA" prepare --dataset "$FULL" --out "$COHORT"
bash "$VQA" demo --dataset "$FULL" --out "$PRIVATE/rebuilt-demo"
diff -qr datasets/pmc_vqa_demo "$PRIVATE/rebuilt-demo"

# 从完整导入独立再生成清单并逐字节比对
bash "$VQA" freeze --dataset "$FULL" --out "$PRIVATE/rebuilt.lock.json"
cmp benchmarks/pmc-vqa/test200.lock.json "$PRIVATE/rebuilt.lock.json"

# 离线 runner/eval 对照
bash "$VQA" run --dataset "$COHORT" --fixed-a --runs-root "$PRIVATE/runs/offline"
```

获取器读取固定 revision 的 ZIP64 目录和所需区段。18,945,102,275 字节整包的 SHA 来自 HF LFS 元数据；本次实际验证的是中央目录 SHA、每个成员的大小、CRC 和 SHA-256。1,440 张原始图总计 229,426,739 字节。完整导入可直接使用仓库中的授权索引。要独立复核授权表和任务配置，可在新目录运行以下命令。

```bash
REV=b56ae594f794867893143b337b4118a835794647
REL=f894057807cc334421784e702ead2c1883583e1b
curl -fL "https://huggingface.co/datasets/RadGenome/PMC-VQA/resolve/$REV/oa_comm_use_file_list.csv" -o "$RAW/oa_comm_use_file_list.csv"
python scripts/pmc_vqa_article_licenses.py --source "$RAW" --out "$PRIVATE/rebuilt-licenses.json"
cmp benchmarks/pmc-vqa/article-licenses.json "$PRIVATE/rebuilt-licenses.json"
curl -fL "https://huggingface.co/datasets/MitakaKuma/AutoMedBench-Full-release/resolve/$REL/tasks/vqa/vqa-pmc-vqa-task.tar.gz" -o "$RAW/vqa-pmc-vqa-task.tar.gz"
tar -xOzf "$RAW/vqa-pmc-vqa-task.tar.gz" automedbench-task/source/tasks/vqa-pmc-vqa-task/config.yaml
```

真实基线使用已获准接收这些图像的 GLM Coding 端点，凭据从 `GLM_API_KEY` 读取。先在完整导入上运行第 1、2、36 题，三题均在固定队列之外；确认服务接受原图并能解析有效选项后再开始单模型全队列。一题一次请求，无工具，timeout 180 s、temperature 0、max tokens 8192、正式并发 2。标准 runner 保留回答和运行失败。全队列入口结束后自动执行 eval，也可用最后一行离线重评分。

```bash
CONFIG=benchmarks/pmc-vqa/baseline.models.json
MODEL=glm-5.3-flash-coding
ama run "$FULL" --episode pmc-vqa-test-clean-000001 --episode pmc-vqa-test-clean-000002 \
  --episode pmc-vqa-test-clean-000036 --config "$CONFIG" --model "$MODEL" \
  --runs-root "$PRIVATE/runs/smoke" --max-calls 1 --timeout 180
# SMOKE_RUN 指向上一步输出的 records 目录
ama eval "$SMOKE_RUN"
bash "$VQA" run --dataset "$COHORT" --model "$MODEL" --config "$CONFIG" \
  --runs-root "$PRIVATE/runs/glm" --workers 2
# RUN 指向全队列入口输出的 run 目录
bash "$VQA" eval --run "$RUN"
```

本次 NAS 检查覆盖 `raw`、`incoming/Automedbench`、`processed` 和 `processed/ama-evaluation` 的常用位置，未见同版副本。实际使用 AMA 工作区已有的 Git 忽略区 `local_data/pmc-vqa/`。全量核验通过 2,000 题与 1,440 个图像摘要，demo 的 8 个文件和评测锁分别独立重建一致。复核 PR 时，离线测试为 1,039 项通过、11 项跳过，覆盖了无评分文件推理、冻结输入篡改、推理代码变更和真实 Ctrl+C。五个模型的归档均已离线复算。可运行 `python -m pip install -e '.[dev]'` 和 `python -m pytest -q` 重跑离线测试。

## 多模型 test200 复现

六个候选模型先做合成读图检查。通过的模型使用同一份 test200 清单、原图和 Decision v3 提示，每题最多调用一次，无工具，单次请求超时 180 秒。冻结清单的前两题用于真题小批检查，两题的首次回答和失败都计入最终分母。[模型配置](../benchmarks/pmc-vqa/multimodel.models.json)

| 端点与协议 | 配置中的模型名 | 发送参数 |
|---|---|---|
| Discovery，`https://discovery-api.intern-ai.org.cn/v1/chat/completions` | `Agents-A1`、`Atria-Dawn`、`Sage-A1.5`、`deepseek-v4.1-flash-1017`、`glm-5.3` | `temperature=0`，`max_tokens=8192`，沿用服务端默认思考设置。图像通过 `image_url.url` 发送。|
| OpenAI，`https://api.openai.com/v1/responses` | `gpt-6.2-sol` | `reasoning.effort=high`，`service_tier=default`，`max_output_tokens=8192`，`store=false`，省略温度。图像通过 `input_image` 发送。|

从上述导入步骤设置好的环境继续，在工作树根目录使用 Bash。下面以 `Agents-A1` 为例，把 `MODEL` 改为表中其他模型名可复现对应运行。通过实验环境分别提供 `PMC_DISCOVERY_TOKEN`、`PMC_OPENAI_TOKEN`。每个模型使用独立的探针与运行目录。

```bash
set -euo pipefail
MODEL=Agents-A1
CONFIG=benchmarks/pmc-vqa/multimodel.models.json
EXP="$PRIVATE/multimodel-replay"
PROBE="$EXP/probes/$MODEL"
CAMPAIGN="$EXP/campaigns/$MODEL"
VQA=scripts/run_pmc_vqa.sh

python -m scripts.probe_pmc_vqa_vision --config "$CONFIG" --model "$MODEL" --out "$PROBE"
```

合成图先要求读出随机的六位数字。若服务返回了回答但数字不匹配，再要求依次读出四色块的英文颜色名。任一图匹配即通过；两图均不匹配或发生调用错误时停在探针阶段。探针命令成功返回 0，在私有输出目录保存 PNG 与 `summary.json`，其中记录期待答案、匹配判定及服务端报告的模型 ID。可用 `--seed 42` 重现随机取值，使用相同字体重现数字图。探针结果说明该模型在该端点能完成一次图像读取，医学题得分由后续真题产生。

```bash
# 从新实验或已存在的 campaign 续跑。已通过的模型可直接复用其探针记录。
python -c 'import json,sys; r=json.load(open(sys.argv[1])); sys.exit(int(not (r["passed"] and r["alias"] == sys.argv[2])))' "$PROBE/summary.json" "$MODEL"
batch_prefix() {
  bash "$VQA" batch --dataset "$COHORT" --config "$CONFIG" --model "$MODEL" \
    --campaign "$CAMPAIGN" --workers 1 --timeout 180 --limit "$1" |
    python -c 'import json,sys; r=json.load(sys.stdin); print(r); sys.exit(int(bool(r["stop_http_status"] or r["remaining_in_prefix"])))'
}
batch_prefix 2
python - "$CAMPAIGN" <<'PY'
import json, sys
from pathlib import Path
from scripts.audit_pmc_vqa_runs import records

campaign = Path(sys.argv[1])
ids = json.loads(Path("benchmarks/pmc-vqa/test200.lock.json").read_text())["episode_ids"][:2]
received = []
for eid in ids:
    intent, = (campaign / "shards" / eid).glob("*/request-intent")
    leaf = intent.parent
    calls = [row for row in records(leaf / "diagnostics.jsonl") if row["kind"] == "model_call"]
    returned = any((c.get("response_metadata") or {}).get("model") or c.get("usage") for c in calls)
    decision, = records(leaf / "decisions.jsonl")
    print(eid, "provider_response", returned, "termination", decision["termination"])
    received.append(returned)
if not any(received):
    sys.exit("Neither pilot call has provider model or usage evidence")
PY
for limit in 16 42 75 110 150 180 200; do batch_prefix "$limit"; done
bash "$VQA" merge --dataset "$COHORT" --campaign "$CAMPAIGN"
bash "$VQA" eval --run "$CAMPAIGN/merged"
python -m scripts.audit_pmc_vqa_runs --dataset "$COHORT" --run "$CAMPAIGN/merged" \
  > "$CAMPAIGN/audit.json"
```

真题小批检查两题的发送记录与终止状态。两题均已派发、未触发端点暂停，且至少一次有服务端模型名或 usage 记录时，才扩展到后续清单。选择继续与回答是否正确无关。`batch` 在推理前从固定清单核对有序题目、提示和原图字节，只读取公开输入。完整参考答案、评分规则和来源记录在准备、合并评分和审计时校验。

`--limit` 指累计清单前缀。客户端在首次 HTTP 调用前写入 `request-intent`，同一运行目录中已标记的题不会再次发送。HTTP 401、402、403、429 停止该批后续派发，解除限制后可用同一个 `CAMPAIGN` 续跑。默认单 worker 在前台执行，Ctrl+C 中止当前调用和整批任务，退出码为 130。显式开启多个 worker 后，Ctrl+C 停止派发新题，等待在途调用落盘后退出。

合并要求 200 题均有派发标记。中断时，已保存的最终助手消息可按 Decision v3 规则离线解析，缺少可核实回答的已派发题保留为执行失败。`merged/sources.json` 逐题指向原生记录。新运行会记录推理代码的 SHA-256，包括 Chat Completions 和 Responses 客户端，续跑时校验。已有档案仍可离线评测，其推理阶段记录没有这项代码指纹。独立审计会比对固定输入、原生消息、调用证据和逐题评分。跨模型复核时重复传 `--run`，每个参数指向一个完整运行。另行报告配额错误、合成探针失败和未完成队列。完整队列才生成 test200 基线。[审计脚本](../scripts/audit_pmc_vqa_runs.py)

```bash
runs=()
for model in Agents-A1 Atria-Dawn Sage-A1.5 deepseek-v4.1-flash-1017 glm-5.3 gpt-6.2-sol; do
  run="$EXP/campaigns/$model/merged"
  if [[ -f "$run/metrics.json" ]]; then runs+=(--run "$run"); fi
done
python -m scripts.audit_pmc_vqa_runs --dataset "$COHORT" "${runs[@]}" > "$EXP/complete-audit.json"
```
