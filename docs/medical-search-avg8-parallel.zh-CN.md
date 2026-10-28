# 双线路并发：8 病例、temperature=1.0、avg@8

按用户最新要求，两条模型线路同时运行，每条线路内部依次处理病例：

| 模型别名 | 接口 | 密钥环境变量 |
|---|---|---|
| qwen36-dashscope | DashScope 官方；qwen3.6-27b，thinking=false | QWEN_API_KEY |
| deepseek-v4-flash | MEDAI；Deepseek-v4 | MEDAI_API_KEY |

沿用此前固定的 8 个病例，每种疾病 2 例；有工具/无工具各独立重复 8 次，计划 256 次病例运行。temperature=1.0、max_tokens=8192、每病例至多 8 次模型调用，末轮禁用工具；四个文本工具和全文返回规则均不变。每条模型线路请求间隔至少 12 秒；HTTP429 在同一请求上最多等待 30/60 秒重试两次，之后保留失败并停止该线路，另一线路可以继续。

Qwen 因接口变化全部重新开始，旧 MEDAI Qwen 结果仅归档，不混入官方 Qwen 的 avg@8。DeepSeek 模型配置和工具未变，复用已有原始记录，不覆盖已有失败；新输出下的 DeepSeek 目录通过符号链接指向旧目录。`experiment.json` 记录复用路径和代码散列。病例选择和 avg@8 定义见 [原实验协议](medical-search-avg8-medai.zh-CN.md)。

新调度脚本：`scripts/medical_search_parallel_avg8.py`。

新结果目录：`runs/medical-search-avg8-split-providers-8cases-t1/`。

- `status.json`：两条线路各自的状态；
- `summary.json`：两模型的进度及完整后才填充的 avg@8；
- `experiment.json` / `models.json`：固定协议、模型路由、复用来源、源文件散列；
- `<模型>/rep-01` 到 `rep-08`：所有请求、工具响应、最终答案及评分。

旧串行实验的调度已退出，新调度 PID 启动时为 20417。已核实两个模型线路都有新增病例记录。既有 DeepSeek 的一次 HTTP429 失败原样保留。不能因失败而重复抽样后选更好的答案。
