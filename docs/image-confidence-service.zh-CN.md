# 领域专家工具与置信度服务

2026-11-04更新：当前网页已切换到9个MedThinkVQA单图描述质量专家，见[新服务说明](caption-quality-experts.zh-CN.md)。下方为旧版诊断正确性专家及其历史部署记录，不代表当前预测头或分数含义。

本机运行 AMA 与工具调度；图像问答、CoT 屏蔽、BERT 编码和领域置信度头均在服务器执行。
当前只注册以下八个工具，PubMed、通用 `analyze_images`、全文、指南、临床试验工具均不再向Agent开放：

| 领域 | 工具名 |
|---|---|
| CT | `ct_expert_with_confidence` |
| MRI | `mri_expert_with_confidence` |
| 超声 | `ultrasound_expert_with_confidence` |
| X光 | `xray_expert_with_confidence` |
| 病理 | `pathology_expert_with_confidence` |
| 核医学（含PET） | `nuclear_medicine_expert_with_confidence` |
| 临床照片 | `clinical_photo_expert_with_confidence` |
| 内镜 | `endoscopy_expert_with_confidence` |

重建／后处理不单列为第九个工具。已有第九个预测头和历史结果保留，当前八个工具不会暗中调用它。

```text
主 Agent（远端 Qwen3.5-9B，经服务共享四副本）
  → 自主选择一个领域专家工具(query, image_ids=[一个ID])
  → 本地验证图片ID，只上传该图与当前query
  → 服务器 Qwen 产生实际 CoT、简短答案、分析和推断的模态
  → 屏蔽该答案在CoT中的文字
  → 冻结BERT + 该工具固定的领域预测头 + 已冻结概率校准
  → 工具返回 answer、analysis、confidence、confidence_details
  → 主 Agent 自主决定继续提问、调用另一领域专家或回答
```

没有按置信度阈值强制选择下一动作，没有 `next_action` 决策规则，也没有修改 Agent 执行循环。
主Agent选择哪个工具，就固定使用哪个领域头；返回值标记 `routing_source=agent_selected_expert`。
图像专家独立报告模态 `detected_modality`。从v3起，与所选领域不符也照常使用所选头评分；
`modality_mismatch` 和 `warnings` 仅为提示，主Agent自己判断适用性，不拦截评分、不暗中切换头。
视觉模型未明确报告模态时标记 `unknown`，同样不影响具名专家打分。

## 启动与配置

```bash
cd /Users/rongcanpei/Desktop/aignite-medical-harness
bash scripts/run_confidence_ui.sh
```

原来的 `bash scripts/run_ui.sh` 默认也进入这份服务配置；`AMA_USE_LEGACY_UI=1` 可显式使用旧入口。
页面：`http://127.0.0.1:7860/`，也可使用 `/medthink` 和 `/tools`。
新入口使用 `ama.confidence.json`：Qwen3.5-9B 与这些预测头的生成模型匹配。
原 `ama.json` 的模型和旧池配置保留，只添加了 `image_analysis_service`。

SSH端口变化时：

```bash
AMA_CONFIDENCE_SSH_PORT=<新端口> bash scripts/run_confidence_ui.sh
```

只建立转发：`bash scripts/connect_confidence_service.sh <SSH端口>`。
当前部署在 workflow_63450194；本地18200通过SSH转发到服务器127.0.0.1:8200。
服务只绑定回环地址，未暴露公网端口。

命令行也可使用相同服务：

```bash
AMA_IMAGE_SERVICE_URL=http://127.0.0.1:18200 AISTUDIO_API_KEY=local \
  .venv/bin/ama chat datasets/rocov2_demo --episode ROCOv2_2023_test_000001 \
  --config ama.confidence.json --model qwen35 --timeout 900 \
  --tools src/ama/medical_tools.py
```

新UI启动脚本只在本机13678代理正在监听时默认使用它，否则直连；`AISTUDIO_TOOL_PROXY` 可显式覆盖。
原有检索实现和旧轨迹仅为历史留存；当前工具列表及工具测试页仅包含八个新专家。

服务器启动命令：

```bash
CUDA_VISIBLE_DEVICES='' LD_LIBRARY_PATH=/usr/lib64 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  /root/venvs/bert-confidence/bin/python -u \
  /root/modality-confidence-experts/code/confidence_service.py \
  --root /root/modality-confidence-experts --port 8200 --keep-occupancy
```

服务器服务在CPU上常驻一个冻结BERT和九个预测头；实际图像与主Agent推理共享现有8000–8003四个GPU副本。
按用户最新约定，当前病例测试网关以 `--keep-occupancy` 启动：登记病例测试共存模式，主Agent和图像专家的请求均不停止占卡。
服务器监控同样允许这些已知模型副本与占卡并行；不会在每次病例请求前后杀掉、重启占卡。
单独注册的训练／重任务仍优先于病例共存模式；未知GPU计算进程不会被当作病例请求忽略。不会新增GPT定时任务。

## 接口

- `GET /health`：实际模型就绪状态、九个头、权重和校准文件SHA。
- `GET /v1/models`、`POST /v1/chat/completions`：经服务器健康检查和共享调度的OpenAI兼容非流式模型接口。
- `POST /v1/analyze-image`：单图问答及置信度。输入 `query`、`image_id`、`mime_type`、`image_base64`，可选 `modality_hint`；不接收服务器文件路径、下载URL或标准答案。
- `POST /v1/experts/<领域>/analyze-image`：当前八个工具使用的具名专家接口；固定对应领域头。仅允许上述八个领域。旧通用HTTP接口为历史客户端兼容保留，但不注册为Agent工具。

主要输出：

```json
{
  "answer": "直接回答",
  "analysis": "可见观察及局限",
  "confidence": 0.73,
  "confidence_details": {
    "status": "experimental_transfer",
    "modality": "xray",
    "routing_source": "agent_selected_expert",
    "scope": "原训练任务与适用范围"
  }
}
```

数值仅为字段示例。具名专家即使模态冲突或未知也正常评分；没有实际CoT或打分失败时才返回 `null` 并给出原因。
图像模型发生长度截断时返回明确错误，不把不完整回答作为成功证据。
HTTP传输失败最多重试2次；图片调用携带相同的 `Idempotency-Key`，已保存的答案可复用，避免重抽。

## 分数含义与边界

这些头原来在单图多选诊断／分类任务上训练并校准。AMA的自由问答、描述性query和反复读图属于新使用分布，
因此输出统一标记 `experimental_transfer`，不声称0.8已在这个场景下验证为80%的正确率。
它预测该次图像专家回答的可靠性，不是整例诊断正确率，也不是充分证据标签。
主Agent收到分数和范围说明；没有把高低分改造成固定检索或停止指令。

## 记录与故障

- AMA会话：`runs/ui/<ID>/messages.json`、`trace.jsonl`、`initial_request.json`。
- 工具返回的答案、置信度、专家身份和范围进入主Agent上下文；视觉专家实际CoT只进入工具metadata和trace。
- 服务器：`/root/modality-confidence-experts/service/requests/<request-id>/`，保存实际请求、原始模型响应、屏蔽后的预测器输入、结果与重试记录。
- 服务进程与日志：同目录的 `launch.json`、`service.json`、`service.log`。
- API失效会返回工具错误，不静默退回无置信度的其他模型；合法回答的置信度计算失败则保留回答并明确返回空分数。

冻结BERT和所有既有头均未重新训练。病理使用登记表中修正过患者／切片分组的 `pathology_grouped_v2`。

## 首版接入验证（历史记录）

已实际通过 MRI、CT、超声、内镜四类图片接口，以及同一CT请求的幂等重放。
另跑了两次完整Agent读图循环：一次读图后自主尝试文献检索，一次读图后直接回答；没有按分数指定路径。
代理修复后的独立PubMed测试返回5篇文章。以上验证接口与执行链路，未建立自由问答的诊断准确率或置信度校准结论。

相关harness测试188项、独立服务测试8项通过。验证记录位于
`local_data/aistudio/confidence_service_20261103/`，完整会话位于 `runs/ui/`。
部署与九个预测头的SHA审计在工作区 `modality-confidence-experts/integration/`。

## 八工具版本验证

`domain-experts-confidence-v2` 已部署。工作台、病例页、Search与工具测试页的新配置均只列八个具名专家，旧工具名提交会被拒绝。
八个服务器接口均进行了真实调用：七个返回有限置信度；一张内镜图被视觉模型判断为临床照片，返回 `domain_mismatch` 和空分数，原始输出完整保留。
这体现模态识别仍可能出错，不代表该内镜图确实属于临床照片，也不构成医学准确率评估。

一次完整Agent测试同时开放八个工具，由Agent自主选择超声专家，取得答案和置信度后自主回答；主Agent请求中没有图片像素。
本次相关harness测试120项、服务测试18项通过，覆盖固定领域端点、错域不切换头、旧工具拒绝、图片ID隔离、CoT隔离以及病例读图状态统计。
另修复了工具测试器把正常的 `model_request` 记录误当作多余执行步骤的问题；原失败报告保留，已有原始轨迹离线复查12项均通过。 修复后另跑一次完整CT工具测试，12项检查全部通过，新旧报告分开保存。

本轮新增记录位于 `local_data/aistudio/confidence_service_20261103/eight_tools/`；服务器接口原始记录在
`/root/modality-confidence-experts/service/validation_eight_experts_20261103/`，完整请求仍按request-id存放。

## v3：冲突提示与解析恢复

当前服务为 `domain-experts-confidence-v3`。八个具名专家不再因模态冲突而跳过评分；返回的0–1分数始终来自所选领域头，
冲突提示仅说明适用范围可能不符，不表示分数已经过跨领域校准，也不指定主Agent下一行动。

解析器兼容完整JSON、代码围栏、JSON前后的说明文字、Markdown的Analysis/Answer段落、字段大小写／常用别名和普通文本回答。
对缺少分析的回答，可原样复用该回答作为分析并明确记录；不另调用模型改写，也不从隐藏CoT或标准答案推断答案。
未知模态保留为unknown；冲突的多个答案、空响应、损坏的结构化输出仍明确报错，长度截断仍拒绝当作完整回答。
解析方式与恢复提示记录在 `trace.parsing` 和工具metadata，原始模型正文保留。

历史轨迹、原始模型输出和已有缓存结果不改写。刷新页面后新建会话／重新运行，使用新规则。

## v4：病例测试保留占卡

当前服务版本为 `domain-experts-confidence-v4`，包含v3的解析与评分修复。
健康接口显示 `gpu_occupancy_policy=coexist_with_case_tests`。
监控为 `/root/gpu_watch_completion_v5.py`；状态包含 `coexist_with_case_tests=true`，不把病例推理自动转换成停止占卡的指令。

## 病例图片目录

新病例测试与Search输入在每张图片ID后附数据集的模态与子模态，例如：

```text
image-1: modality=CT, sub_modality=Contrast-enhanced CT
image-2: modality=MRI, sub_modality=Diffusion MRI
```

目录只读取这两个字段，并按数据集的受控标签词表过滤。异常自由文本写为unknown；不根据图注、标题、标准诊断或部位推断标签。
主Agent自主选择专家，没有按模态写死工具调用。未直接附图时，原始像素仍只由工具按ID读取。
没有源标签的普通上传维持ID目录，不自动猜测模态。

每次运行的 `image_mapping`、消息历史、首个实际API请求与trace会记录这些标签。历史运行保持原样。
影像描述可能包含诊断，新病例运行不再允许通过 `include_findings=true` 拼入输入；标准答案与讨论继续只用于人工／离线评估。
