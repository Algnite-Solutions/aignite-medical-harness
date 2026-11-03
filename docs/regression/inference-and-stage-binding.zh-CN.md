# 统一 inference 配置与运行时 stage 归属

regression 配置使用 `ama-regression-site-v1`。普通 `ama run` 的模型配置读取方式不变；新的运行输出使用 Decision v3。

## 配置只维护一次

```json
{
  "schema": "ama-regression-site-v1",
  "nas_root": "/Volumes/nas-data",
  "inference": {"thinking": true, "temperature": 0, "max_tokens": 8192},
  "benchmarks": {
    "mimic-cdm": {"enabled": true, "view": "interactive"},
    "mimic-cxr": {"enabled": true},
    "pathvqa": {"enabled": false},
    "rocov2": {"enabled": false},
    "symptom2disease": {"enabled": false}
  }
}
```

默认值即 thinking=true、temperature=0、max_tokens=8192。任务可增加 `inference` 对象，仅覆盖其中显式声明的字段；省略表示继承，null 不表示继承。默认启用的 CDM 与 CXR 没有任务级覆盖。

execution 配置仍选择 `model` 和 `model_config_file`，并管理 concurrency、请求超时与每任务调用/总耗时预算。还需显式声明：

```json
{
  "thinking_adapter": "qwen_chat_template",
  "model_capabilities": {"vision": true, "tools": true}
}
```

这些是已有完整 execution 配置的附加字段，不是完整示例。能力声明应基于已完成的服务能力验证。`qwen_chat_template` 用于已验证的 Qwen 服务，将 thinking 映射为 `chat_template_kwargs.enable_thinking`；未知 mapping 或非 Qwen 请求模型在预检失败，不把服务商默认值当作显式开启。

解析顺序：模型连接及原 provider 参数 → benchmark 共享 inference → 单任务 inference。额外采样参数和其他 template 参数保留。配置不从 NAS scope 中复制或采用旧的模型/预算设置：模型来自 execution 指定文件，能力和预算来自 execution。NAS 数据锁、scorer 和证据文件保持不变。

```sh
ama regression check --config site.json --execution-config execution.json
ama regression run --config site.json --execution-config execution.json --output NEW_DIRECTORY
```

`check` 不读密钥或调用模型。它与执行使用同一个 resolver；每任务的实际模型配置保存到私有 `private/<benchmark>/model.json`，请求参数摘要和指纹记录到报告。共享 ama.json 不会被改写。

## 模型不管理 stage ID

`turn_id` 保留为存储字段，语义是数据集 stage；不是模型/工具交互次数。v3 模型只返回 answer、citations、reasoning_summary，runner 绑定实际 turn_id 后交给现有 scorer。若模型仍输出顶层 turn_id，原值仅作审计，不改写运行时归属，也不因此判答案无效。严格三字段格式诊断与运行验收分开记录。

system prompt 仍由数据集 `instructions.txt`（或显式 override）与 runner 的通用协议拼接。Markdown Dataset Card 不参与运行时提示加载。工具定义仍来自本地 adapter 或远端 `/v1/info`，通过 API tools 字段传给模型。

citations 只接受已释放的 evidence ID。Observation 和工具的 evidence release 记录保留来源、病例及 stage；工具来源关联 call_id。一调用可释放多个证据，call_id 本身不自动成为引用。原始工具历史保留供审计和 MedAgentBench 评分。工具批内仍串行，病例间可并发；本次不引入 context writer 或 event_id。

## 比较边界

新运行记录 output_contract_version=3 及实际 instructions / 通用 prompt / system prompt 的 SHA-256。旧 v2 输出与错误 ID 判定保持原样；跨协议或 prompt 的恢复被拒绝。回归比较使用每任务实际配置指纹，不能以基础模型别名相同宣称可比。

每次 DGX 运行独立保存报告，分别展示医学分数、引用/输出有效性、截断与工具错误；不自动换参数或选择性补跑。

## 并发与请求启动限速

execution 可组合 `concurrency: 4` 与以下 pacing-only 策略：

```json
{
  "recovery": {
    "request_interval_seconds": 1.5,
    "max_episode_attempts": 1,
    "max_rate_limit_recoveries": 0
  }
}
```

该组合使用标准并发 runner，所有 worker 共用请求启动间隔，但不等待前一个请求结束才发送下一个。每个病例仍有独立模型客户端、工具会话及记录。并发模式不允许重试或 resume；429 会停止后续调度，在途调用保存记录并清理会话。开启重试的 recovery 仍限并发 1。运行预算包含排队等待，不能直接将并发实验预算复用于串行实验。

报告新增 length_finish_calls、transport_error_calls 和 empty_final_text_turns。明确确认空最终文本且没有其他基础设施故障时，细分 model_output_truncated / model_output_invalid；预算耗尽与取消也单列。所有原验收检查保持不变，分类更精确不代表结果通过。
