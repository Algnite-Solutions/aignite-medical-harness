# 阶段3：版本化远端工具、初始化与会话契约

更新：2026-10-26。本阶段实现代码与合成契约验证，不代表 Spark 已部署 AMA 工具服务或真实 cohort 已就绪。
继续使用同一 PR 的七个阶段；候选部署在阶段4，两个真实模型的600条sample及完整回归在阶段5。
现有模型服务保持独立，本阶段不重建、重启或切换模型 / 共享工具环境。

## 当前可用范围

唯一内置生产适配器为已合并的 MIMIC-CDM 五个工具：`physical_examination`、`laboratory_results`、`microbiology`、`list_imaging`、`imaging`。
它复用现有 `make_case_tools`，最后一个工具返回影像报告文本，不是视觉专家。
原 open100 interactive cohort 与可信身份仍缺失；不能用源2400例、重新抽样或合成病例冒充真实初始化就绪。

CXR / PathVQA 的图像输入协议不等于远端视觉专家已接入。#14、#16、#17、#18、#21仍未合并，其实现没有复制到本阶段。
缺失的检索 / 视觉专家 / MedAgentBench等适配器明确unsupported，不按空工具集合判定通过。
图像内容传输与未来turn可见性只通过测试中的合成适配器验证。
后续部署方可用Python `RegisteredData(..., adapters=...)` 显式注入经审核适配器；默认CLI只注册CDM，没有可启用的测试假工具。

## 安装与明确的入口

```sh
python -m pip install '.[remote-tools]'
ama tools init --config /path/to/private-init.json
ama tools check --config /path/to/private-server.json
ama tools serve --config /path/to/private-server.json
ama tools probe --config /path/to/private-client.json
# 使用原Agent、标准runner和独立eval；不能同时指定本地--tools。
ama run /path/to/inputs --model MODEL --remote-tools /path/to/private-client.json
```

`remote-tools`可选依赖包含jsonschema和Pillow；本地Tool / Agent及阶段2离线check不依赖该extra。
`ama regression check`保持离线，不自动访问远端；`ama tools probe`才显式联网。
probe只核对info和未知endpoint负探针，不创建病例、调用模型或声称任务工具已完成真实验收。
`ama tools`不加载.env；原`ama run`的.env行为保持不变。认证只接受配置中的环境变量名，不接受配置文件内的token值。

## NAS权威存储与显式初始化

NAS是唯一权威数据来源，mini不复制sample/full图像或raw。阶段2的小型inputs / locks与评分资源仍分离。
阶段3初始化由**工具侧**操作者执行，输出到独立受控数据卷的派生区，禁止指向源目录或覆盖旧发布物。
这里的SQLite是工具侧的病例ID查询索引，不是mini的数据副本；不复制图像，不导入targets / eval规则。
已有NAS processed数据是本适配器的输入；没有伪造尚未合并检索组件的全文 / 向量索引。

初始化配置schema：

```json
{
  "schema": "ama-tools-init-v1",
  "input_directory": "/path/to/prepared/open100/inputs",
  "input_lock_sha256": "<trusted 64 hex>",
  "source_lock_sha256": "<trusted original cohort 64 hex>",
  "tool_source": "/path/to/NAS/original-open100-interactive",
  "tool_lock_sha256": "<trusted tools/tool-data.json 64 hex>",
  "data_version": "open100-tools-v1",
  "output_directory": "/path/on/tools-host/derived/open100-tools-v1"
}
```

摘要必须来自已审核的准备产物。阶段2新生成的 `tools/tool-data.json`同时绑定input lock、原cohort source lock和cases / mapping实际SHA256。
旧工具描述缺少这两个绑定时明确阻塞，需显式重新prepare；不能仅对当前源重新hash就自称原版本。

执行顺序为：验证原输入及工具锁 → 只读加载经锁定NAS病例 / mapping → 校验精确病例集合、初始HPI及合法工具字段 → 建SQLite表与病例ID / turn索引 → 校验实际数据库 → 登记不可变身份。
病例及嵌套lab / microbiology / imaging字段严格白名单，禁止evaluator额外字段进入数据库；源子文件拒绝symlink。
派生产物只有 `data.sqlite3`、`registration.json`；失败或Ctrl-C清理未完成输出，不覆盖源数据。
登记覆盖输入锁 / 原cohort锁 / 工具锁、实际源文件hash、adapter与协议版本、实际工具schema digest、数据库完整字节及病例 / turn计数。

启动与 `tools check`只验证现有登记摘要、数据库实际hash / integrity / 计数及真实backend schema。SQLite使用只读immutable连接，每次使用后明确关闭。
服务不需要再次读取NAS源，不会在启动时导入、建库、建索引或修复漂移。缺失或不一致退出2，不登记为ready。

## 服务与客户端配置

服务配置schema `ama-tools-server-v1`包含：`data_directory`、`registration_sha256`、`code_version`、`environment_id`、`token_env`、`work_directory`，以及可选host / port / ttl_seconds / max_sessions。
`code_version`与环境标识来自受控部署记录；阶段4再关联NAS发布清单/包SHA和实际Docker image ID。work_directory是工具侧临时会话区，与不可变数据库分开。
每个会话从只读DB加载独立病例副本；写入只发生在会话内存 / 临时区，不修改基准DB。

客户端schema为 `ama-tools-client-v1`，base_url是服务根地址，不能附带 `/v1`、URL用户信息、query或fragment：

```json
{
  "schema": "ama-tools-client-v1",
  "base_url": "https://tools.example",
  "token_env": "AMA_TOOLS_TOKEN",
  "code_version": "<expected deployed code SHA>",
  "environment_id": "<expected candidate identity>",
  "tool_schema_sha256": "<expected 64 hex>",
  "data": {
    "version": "open100-tools-v1",
    "registration_sha256": "<expected 64 hex>",
    "database_sha256": "<expected 64 hex>",
    "source_lock_sha256": "<expected 64 hex>",
    "input_lock_sha256": "<expected 64 hex>",
    "adapter": "mimic-cdm",
    "adapter_version": "mimic-cdm-read-v1"
  },
  "connect_timeout_seconds": 5.0,
  "request_timeout_seconds": 60.0
}
```

expected值必须来自经审核的登记 / 部署记录，不能用同一次未验证的info响应自行覆盖期望。
客户端实际比较协议、代码、环境、完整data身份、返回工具定义的重算digest与预期schema。会话创建也再次核对版本 / schema；任何不匹配都不调用模型。
连接超时和请求超时分开。所有HTTP操作都不自动重试；尤其POST创建、释放证据和calls可能已有副作用。
超时 / 断连后会话标记uncertain，不再推进或重发状态性操作；finally尝试DELETE，失败 / 中断如实审计，TTL仅为兜底。

## 线上的v1契约

所有endpoint需 `Authorization: Bearer <来自env的token>` 与 `X-AMA-Tools-Protocol: ama-tools-v1`。
错误响应只含固定类别，不反射原始异常、内部路径、请求体或token；默认HTTP请求日志关闭。

| endpoint | 请求 / 返回边界 |
|---|---|
| `GET /v1/info` | 协议、代码 / 环境标识、实际工具定义及schema摘要、初始化data身份与ready状态；cleanup_failures非零不能通过客户端探针 |
| `POST /v1/sessions` | 客户端预先生成32位随机session_id，并提交data版本 / 登记摘要 / schema摘要与episode；服务仅接受已登记病例，拒绝重复ID和容量溢出 |
| `POST /v1/sessions/{id}/evidence` | turn_id、严格对应已登记当前turn的有序evidence_ids和有界图像内容；仅允许单调释放下一turn，不能信任任意客户端visible声明 |
| `POST /v1/sessions/{id}/calls` | 原模型call_id、工具名、JSON arguments；服务按JSON Schema验证类型、必填、范围和额外字段，再执行真实绑定工具 |
| `DELETE /v1/sessions/{id}` | 幂等清理，包括创建已生效但响应丢失的session；关闭backend并清理会话区，失败明确返回错误 |

calls只在已释放证据后执行。call_id在同一会话内先保留再调用，重复请求返回冲突，绝不再次执行；不同病例会话可使用相同模型call_id而不共享状态。
HTTP200仍需检查显式 `ok|partial|error`。ok不能带error，partial / error必须有错误类别；error不能释放图像或证据。
旧handler返回明确JSON错误对象时会映射为失败，不根据任意自然文本猜测错误。
调用后的内容 / 图像转换出错也重建合法error响应，不留下ok+error或部分证据。
backend释放证据后异常可能有部分副作用，服务会使该session失效并关闭，不能重发继续推进。

## 图像与扩展点

图像通过受限base64内容、媒体类型、SHA256及evidence_id传输，不传mini路径或信任远端路径可在mini读取。
当前v1限制：JSON body32MiB、单图4MiB、每次最多4图、单图20M像素；JPEG / PNG / WebP / GIF须实际解码校验，声明类型 / hash不符会失败。
服务将已释放图像放入会话目录，只允许返回会话内已释放或派生的图像。所有输出图像必须有同一响应中唯一释放的证据ID。
客户端先校验全部返回图像再写入该run独立缓存，原Agent继续使用model.image读取本地缓存文件。历史不写base64。
这些少量已释放证据 / 派生结果缓存属于运行记录，不是NAS全集复制。
服务端缓存按DELETE / TTL清理；客户端结果缓存随run保留，不能在评分 / 历史仍引用时提前删掉。运行记录清理沿用内网保留策略。

现有Tool的兼容扩展为 `invoke_call(arguments, call_id)`与ToolResult的status / error，默认本地handler仍用原invoke路径。
服务backend会话有显式release钩子，接受已验证当前证据和会话内图像；这不是照搬尚未合并#16的Tool.on_images。
待#16 / #21合并后再审核图像查询绑定和检索接口，不把当前通用传输测试称为视觉专家验收。

## 标准Agent、评分与清理审计

execute使用原Agent主循环，每病例通过context finally关闭远端会话，chat、失败、取消和未yield的创建失败同样尝试清理。
client可复用，但每次run只保存本run事件；所有调用 / 释放 / 清理事件带episode、session、turn与原call_id配对信息。

医学Decision与环境状态分离：最终回答仍可保持 `termination=completed` 并进入原scorer；独立的tool_failures / tool_status与诊断事件保留失败。
任何远端partial / error、Agent本地坏参数 / 未知工具、清理失败均使manifest.tool_status=error与运行CLI非零，不能被后续最终回答掩盖；chat也保留这一状态。
未执行turn明确tool_status=not_run。本地历史实验的最终回答 / scorer语义保留，不将环境问题偷偷改写为医学错误。
阶段5验收必须同时读取独立工具状态，不能只看医学分数。会话TTL、停止清理会尝试全部session；单个backend清理失败不会阻止其他病例清理，并保留明确失败计数。

## 本阶段验证与未完成项

2026-10-26最终全量离线测试 **348 passed**，包含真实HTTP loopback成功 / 负探针、HTTP200工具失败、timeout未知结果无重试、断连、重复call、版本 / schema / 全data身份、跨病例、未来图像、初始化源漂移 / 无targets、启动只读、取消 / 批量清理失败、execute→eval医学Decision保留和同client跨run隔离。
wheel已构建并安装到独立目录，仓库外console的list / check / tools init / check / help通过；合成100例完成显式初始化和只读登记检查。屏蔽jsonschema / Pillow导入后，本地Tool、Agent及离线regression check仍可用。
这些都是合成数据测试；没有运行MedAI / DGX真实模型推理，没有将缺失原open100冒充初始化就绪，也没有部署Spark工具服务。
阶段4入口见[双镜像与NAS候选部署](container-deployment.zh-CN.md)；实际构建、最小只读挂载、候选部署、账户权限和远端网络/服务验收另行登记。
