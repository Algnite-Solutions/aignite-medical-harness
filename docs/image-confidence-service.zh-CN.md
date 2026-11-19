# 通用 SII 影像工具

`image_expert_with_confidence` 每次读取一张已释放的图像。服务用固定提示生成图片描述，
将原始完整 CoT 输入冻结的 SII-Decision-4B-Full，拼接最后一层末 token 和有效 token
均值，再由稳定版 MLP 输出 0–1 的图像描述质量分。病史、选项、参考图注和 Agent 查询
不参与描述和打分。模型缺少完整 CoT 时，返回描述以及分数缺失原因。截断的描述会报告调用错误。

Agent 可见描述、分数及 `confidence_details`，其中 `version` 为
`sii-confidence-v1.0.0`，`target` 为 `reference_guided_image_description_quality`。
主 Agent 根据结果自主选证和推理。原始专家 CoT 只保存在本地工具轨迹中。

## 启动

在放有 SII 基座的机器上，使用含 PyTorch、Transformers、Accelerate、safetensors
和 AMA Web 依赖的推理环境。模型配置中的 `qwen35-b` 应指向能返回原始
reasoning 的 Qwen3.5-9B OpenAI 兼容接口。服务使用冻结版本的生成参数并在启动时校验权重。

```bash
python -m ama.sii_image_service \
  --config ama.json --caption-model qwen35-b \
  --sii-model /home/admin/SII-Decision-4B-Full \
  --head /ossfs/workspace/confidence-artifacts/releases/sii-confidence-v1.0.0/model/head.safetensors \
  --device cuda:0 --port 18210
```

服务监听云端 `127.0.0.1:18210`，`GET /health` 返回已载入的版本。
在现有 SSH 会话上配置本地端口转发后，由 `ama.json` 的 `sii_image_service.base_url`
或环境变量 `AMA_SII_IMAGE_SERVICE_URL` 指向该端口。网页连接主 Agent 所用的模型池另行配置。
预测头由持久化目录加载，公共 4B 基座留在服务器本地磁盘。
