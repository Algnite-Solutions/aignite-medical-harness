# MedAgentBench 本地实验室

入口：<http://127.0.0.1:7860/medagentbench>。与 Search 共用 AMA Web 服务和 H20 的 8000–8003 模型池，但任务环境、历史、工具和评分独立。

## 使用

- 按类型或文本搜索官方 v2 的 300 个任务。自动运行会独立执行所选任务；逐步调试允许每轮暂停、查看工具返回，再选择下一步或补充指令。
- “批量测试数据集”按当前筛选列表的开头顺序运行 N 例，每例一次，独立上下文。默认上限 8 轮，FINISH 也消耗一轮。
- 右侧 9 个官方工具定义可直接编辑请求并测试。GET 访问真实 FHIR；POST 使用官方基准的 JSON 语法检查与模拟接受，不发 HTTP POST、不写病历、不验证 FHIR schema。
- 点击执行记录查看实际 Messages、完整请求、API 返回的 reasoning、工具参数与完整结果、评分依赖的参考查询。API 没返回 reasoning 时明确显示缺失。
- 停止是协作取消：已发出的模型请求可能需要等待返回，但停止之后不再执行新工具。所有已收到内容保留。

## 评分与协议

采用固定 upstream commit `99260117137b09f04837a8c18d18a1107efa55ae` 的任务 prompt、工具定义，以及官方 Box 发布的 refsol.py。副本与 SHA256 在 `local_data/medagentbench/SOURCE.json`；每次运行再独立保存这些源码及数据快照。

标准答案、eval_MRN 不额外拼接到模型输入。任务本身给出的 MRN 保持原样。官方任务使用固定时间 2023-11-13，而非当前日期。

有意保留官方评分器的 task5/task9 route object/string 矛盾，页面单列提示，不静默修改成绩。评分网络失败单列 `grading_error`；未输出 FINISH、轮数耗尽与模型截断各有独立状态。工具返回空 Bundle 是成功查询但没有匹配结果，与网络错误不同。

相对上游执行器的适配：GET 仅允许访问配置的本机 FHIR 服务及其分页链接，修复 URL 的格式参数拼接，增加 30 秒超时与最多两次暂时性错误重试，统一 FHIR JSON 媒体类型。FINISH 的原始正文直接交给官方任务评分器，另记是否为合法 JSON 数组；写入类任务可能只依据 POST 历史评分，不额外用终止答案格式拦截。额外指令、人工插话或改变 8 轮预算标记为自定义协议。使用 Qwen 官方 Thinking 参数，不把模型自评当作官方任务评分。

## 记录

`runs/ui/medagentbench/<运行ID>/`：

- `report.json`：状态、配置、逐例结果、协议是否修改。
- `trace.jsonl`：每步完整输入、原始模型返回与 reasoning、工具调用结果、官方评分。
- `initial_request.json`：第一次实际模型请求，不包含鉴权 Header。
- `<task_id>_result.json`：单例答案、成绩、完整历史。
- 官方 task、prompt、tool、grader 的固定副本。

工具直测独立保存在 `runs/ui/medagentbench/tool-tests/`。ZIP 导出包含所选运行所有文件。历史运行只读；服务重启后未完成运行标记 interrupted，不偷偷续跑。

## FHIR 后端

官方 `jyxsu6/medagentbench:latest` 镜像提供 HAPI FHIR 7.6 的 Java WAR、配置和 H2 数据文件。本机没有 Docker，因此提取同一镜像的应用与数据层，校验镜像 manifest 中的 SHA256，使用隔离 Java 17 运行。未以任务答案伪造 FHIR 数据。数据库只监听 127.0.0.1:8080。

运行路径及精确版本在 `local_data/medagentbench/runtime.json`；镜像层、原始数据库与 Java 存于 `/Users/rongcanpei/Documents/ChatGPT/agent-GPU/medagentbench_runtime/`。FHIR 使用单独数据库工作副本，保留下载的原始层及校验记录。

```bash
cd /Users/rongcanpei/Desktop/aignite-medical-harness
.venv/bin/python scripts/medagentbench_fhir.py status
.venv/bin/python scripts/medagentbench_fhir.py start
# 仅停止该脚本记录并核验的 FHIR Java 进程：
.venv/bin/python scripts/medagentbench_fhir.py stop
# 平时启动整个前端：
bash scripts/run_ui.sh
```

页面就绪检查需同时通过 FHIR CapabilityStatement、患者计数及任务患者标识查询与本地任务源文件校验。模型仍使用用户的 H20 共享池，自动协调 GPU 占卡让位。后台离线 Judge 独立运行，不因启动或重启前端被停止。

本次官方镜像实查：695 条 Patient 资源；v2 测试集引用 98 个不同的 eval_MRN，另 2 道 task1 是患者不存在题。论文描述的 100 名患者不等于整个发布镜像中的 Patient 总数。


## 2026-10-26 真实验收

- 37 项后端/Web/共享池测试通过；浏览器验证任务切换、逐步暂停/继续、真实 GET、模拟 POST、完整事件详情与历史读取，ZIP 导出与原始 trace 字节一致。
- 9 个工具逐个通过协议测试（6 GET 真实 HTTP 200、3 POST 模拟），3 类写入资源的前后总数不变。补充验证分页下一页可以读取；Condition 的 problem-list-item 条件在示例患者返回空，去掉 category 后能读到记录。空结果不等同网络故障。
- Qwen 真实验收批次 `20261026T153149-dd5e1ddc`：每类首题各 1 次，共 10 例，20 次模型请求和原始 reasoning；四个 H20 端口均实际使用，Thinking 开启。官方通过 4、未通过 5、无效动作 1，无工具传输错误或模型长度截断。这是环境验收，不是 300 题准确率。
- 先前单例逐步任务 `20261026T152743-d52c6018` 成功查询 MRN。初版适配验收 `20261026T152911-d78e82ff` 的额外 FINISH JSON 拦截已移除；原记录完整保留，独立离线核对在 `adapter_compatibility_audit.json`，没有覆盖旧评分或输出。
- 验收目录 `local_data/aistudio/medagentbench_ui_20261026/` 含 live_tools.json、live_agent_acceptance.json、dataset_validation.json、tests_final.xml、源码快照与校验和、frontend.png。所有运行原始文件在 `runs/ui/medagentbench/`。
