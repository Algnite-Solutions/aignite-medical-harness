# MedGemma MRI AMA 工具

AMA 通过 HTTP 调用独立 MRI 服务，使用通用 Tool 和 ToolResult 接口，
不启动模型，不管理容器。服务部署、鉴权文件、病例清单和缓存由独立服务端
项目管理，不纳入 AMA 仓库。可审阅的计算示例位于 `examples/medgemma_backend/`。

## 调用方式

设置 `MRI_EPISODE_BINDINGS` 为可信操作员准备的映射文件：

```json
{"/absolute/dataset":{"episode001":{"case_id":"case001","sequences":["T2"]}}}
```

映射只允许当前已授权的单轮病例，不含诊断标签、答案或未来轮次信息。
设置 `MRI_KEY_FILE` 为本地鉴权文件；`MRI_PORT` 默认 8771。
远程服务通过 SSH 转发到本机回环端口。运行 AMA 时传入：

```sh
--tools src/ama/medgemma_mri_tools.py
```

`make_tools` 将当前数据集和 episode 绑定到病例与序列。模型调用：

```json
{"sequence":"T2","question":"Describe visible abnormalities.","slices":16}
```

适配器补全 case_id，POST 到 `http://127.0.0.1:8771/read`，使用
`X-API-Key`。不发送影像、不访问 NAS、不接触检索报告。禁止重定向，
忽略代理环境变量，超时 150 秒，响应上限 64 KiB。

## 服务接口约定

请求 schema 为 `ama.medgemma_mri.schema.ReadRequest`：case_id、sequence、
question（1–2000 字符）、slices（默认 16，上限 32）。服务端必须通过
受控清单解析病例及序列，不接受模型提供的文件路径。

响应 schema 为 `Observation`，包含原始回答、请求回显、模型版本、预处理版本、
影像 SHA256、原始及规范化尺寸、实际切片索引与 RAS 坐标、归一化参数和证据 ID。
`source=current_mri_model_observation` 区别于历史检索资料。
`execution_success`、`format_valid` 与 `clinical_correctness=not_evaluated`
分开记录，模型观察不作为标准答案或校准概率。

适配器校验返回 schema 和请求绑定后，将有界 JSON 放入 ToolResult.text，
并通过 evidence_ids 保留来源；网络错误、无效响应及超限返回错误，不产生证据 ID。
HTTP 服务应实现鉴权、请求上限、并发限制及超时。其部署实现不随本仓库分发。
检索与读片可由自定义 make_tools 合并注册，结果不会自动相互输入。

## 当前验证与限制

已迁移至 main 的 163e961，独立于影像检索分支，沿用 AMA 公共工具接口。
合成测试覆盖参数、病例/序列绑定、越界和符号链接、摘要、输入限制、切片追溯，
以及通过 load_tools / Tool.invoke 调用适配器。假后端结果不是临床证据。

2026-11-03 DGX 只读检查确认 ARM64 GB10、rootless Docker 和已有模型目录。
先前 95% GPU 利用率只是瞬时快照，后续六次采样均为 0%，不能据此前者判断持续满载。
未启动新模型，未验证权重完整性、真实 HTTP 服务、实际资源峰值或 MRI 临床质量。
未修改既有检索、vLLM、Qdrant 或其他容器。

运行合成测试：

```sh
python -m pip install -r examples/medgemma_backend/requirements-test.txt
PYTHONPATH=src python -m pytest tests/test_medgemma_mri.py -q
```
