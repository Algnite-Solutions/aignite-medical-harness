# 阶段2：注册、配置与输入预检契约

当前统一评测工作累积在同一个 PR 的七个阶段，阶段1–3已经实现，阶段4–7仍待交付。
本阶段只做离线准备和静态预检，不调用模型、状态性工具或远端服务。

**NAS 是数据唯一权威存储。mini 不复制 sample/full 大图像或原始数据。** 本地仅保留小型元数据、锁、配置和运行记录；图片、参考答案、评分规则和工具源数据以受限 NAS 资源引用访问。

## 安装后的入口

```sh
ama regression list
ama regression list --config /path/to/site.json --suite full
ama regression check --config /path/to/site.json --suite sample
ama regression check --config /path/to/site.json --suite full --benchmark pathvqa
ama regression prepare --help
```

命令在标准 `ama` Python 包中实现，不依赖仓库 `scripts/`。预检不加载 `.env`，不读取 API key 的值。
`list` 展示五个注册任务、显式启用状态、所选 suite 是否配置、scorer、视觉 / 工具能力要求及已知工具名，不访问数据集。
默认只启用 MIMIC-CDM interactive、MIMIC-CXR、PathVQA；其余禁用。增加注册项不会自动启用。

`check` 输出 JSON，固定 `stage=input_preflight`、`acceptance=not_run`、`remote_readiness=not_checked`、`storage_mode=nas_readonly_reference`。
`ready` 只表示输入身份和静态配置通过，不表示参考答案、远端工具、模型能力或运行预算已实测。
禁用任务显示 `disabled`，不触盘、不计入 ready；缺少所选 scope 显示 blocked，sample/full 不回退。
命令正常完成返回0，参数 / 配置 / 数据 / 锁 / 前置缺失返回2；本阶段没有模型运行失败的退出1路径。
报告只包含注册名称、计数和固定类别，不输出病例 ID、观察 / 答案文本、配置值、内部路径或原始异常。

## 站点配置

正式 schema 为 `ama-regression-site-v1`，模板见 [regression.example.json](../../benchmarks/regression.example.json)。
旧的准备审计草案另存 [regression.preparation.example.json](../../benchmarks/regression.preparation.example.json)，继续供历史审计脚本使用，不能传给新 check。
所有配置对象拒绝未知字段。未知任务、错误 scorer、错误 view / version、非布尔 enabled 及非法数值均报配置错误。
未出现在站点配置中的已注册任务按禁用处理。`--benchmark` 只筛选已配置状态，不隐式启用。

每个 `sample` / `full` 分别绑定一个完整 scope；`null` 表示尚未准备。离线 prepare 在私有输出生成 `scope.json`，填入对应 scope 后，显式补充模型和预算：

```json
{
  "version": "pr100",
  "scorer": "pathvqa_v1",
  "inputs": {"directory": "/path/to/bundle/inputs", "lock_sha256": "<64 hex>",
             "artifact_root": "/path/to/NAS/pathvqa-task/artifacts"},
  "evaluation": {"directory": "/path/to/bundle/evaluation", "lock_sha256": "<64 hex>",
                 "targets_file": "/path/to/NAS/pathvqa-task/targets.jsonl",
                 "rules_file": "/path/to/NAS/pathvqa-task/eval.json"},
  "model": {
    "alias": "site-model",
    "base_url": "https://model.example/v1",
    "model": "served-model-id",
    "api_key_env": "AMA_MODEL_API_KEY",
    "vision": true,
    "tools": false,
    "identity": null,
    "temperature": 0.0,
    "max_tokens": null,
    "chat_template_kwargs": {"enable_thinking": false},
    "tool_call_parser": null
  },
  "budget": null,
  "tool_data": null
}
```

示例中的占位 hash 不是可用锁。路径相对配置文件目录解析；小型输入元数据目录必须名为 `inputs`，评分锁目录必须声明为同级 `evaluation`。
图像由 `inputs.artifact_root` 显式指向 NAS 的 `artifacts` 资源目录，不能指定整个含 targets 的 dataset 根，也不能使用符号链接代替映射。输入锁固定其所选相对路径与内容身份，NAS挂载位置变化时可显式重新绑定同内容的资源根。
check 只做评分锁目录的词法布局检查，不解析、遍历、stat 或打开该评分目录，也不校验 scoring lock 的内容。本地评分锁目录或NAS评分资源不可访问也不影响输入预检，报告始终明确 `evaluation_status=not_checked`。

模型能力为站点声明，按任务需求静态检查；不发请求证明服务真的支持图像 / 工具。
`vision` / `tools` 可显式为null，表示尚未验证；所需能力为null时阻塞并报告`model_capability_unverified`，为false时报告`model_capability_missing`。不需要的能力未验证不会阻塞该任务。
模型请求参数可无损转换为现有 `ama.Model` 配置，支持 `temperature`、`max_tokens`、JSON `chat_template_kwargs`、`tool_call_parser=antangel`，以及可选的 `top_p`、`top_k`、`min_p`、`presence_penalty`、`repetition_penalty`，不会引入第二套推理逻辑。可选采样参数仅在配置中明确填写时发送；省略时保持现有行为，并全部纳入模型配置指纹。`top_p` 范围为 `(0, 1]`，`top_k` 为正整数或 `-1`，`min_p` 范围为 `[0, 1]`，`presence_penalty` 范围为 `[-2, 2]`，`repetition_penalty` 必须大于零。
密钥仅接受 `api_key_env` 变量名，不接受明文 key；端点 URL 禁止用户信息、query 和 fragment。模型只提供别名时允许预检通过，但报告明确 `alias_only` 复现限制。

预算显式配置 `max_calls_per_turn` 正整数、`request_timeout_seconds` 正有限数，可选 `max_run_seconds` / `max_cost_usd` 正有限数，以及 `evidence=unmeasured|measured`。
`model` / `budget` 为 null 会保留输入核验计数并报告 blocked；prepare 不编造预算值。`measured` 仍只是站点声明，check 不认证容量证据。
预算为 unmeasured 也可通过静态预检，真实预算与服务容量的实测留阶段5。

需要工具的任务必须声明 `tool_data`：`source_version`、`transform_version`、`data_sha256` / `database_sha256` / `index_sha256` 与 `status=unprepared|prepared`。
prepared 至少提供一种身份，可通过 `resource_root` 描述 NAS 工具源资源根。该描述不等于远端就绪；阶段3的[远端工具契约](remote-tools.zh-CN.md)提供独立的初始化、登记检查与显式联网probe。regression check仍保持离线，不读取工具数据库、病例文件或索引。

### 双模型站点配置

本站确定MedAI `deepseek-v4-flash`与Spark `qwen3.6`基座均运行全部三个启用任务。当前schema每个scope只绑定一个model，因此使用两份私有site文件；相同任务的inputs、evaluation、tool_data与版本完全一致，只替换model并分别设置预算。不存在自动fallback或按模型跳过视觉任务。

- `local_data/regression-step2/site.medai-deepseek-v4-flash.json`：MedAI端点及请求ID复用根目录ama.json已有的`deepseek-v4-flash`，密钥变量为`MEDAI_API_KEY`。
- `local_data/regression-step2/site.dgx-qwen36.json`：私有Spark地址，请求ID为`qwen3.6`，密钥变量为`DGX_API_KEY`；当前服务清单查询不要求认证，但现有ama.Model仍要求环境变量非空。无认证部署可由操作者设置非敏感占位值；启用认证后使用实际token，不硬编码在配置中。
- 同目录`models.json`为标准ama模型配置，保存两个模型的请求参数，供后续标准run使用；它不声明回归范围或模型能力。

这三份本地文件不提交，也不是全局默认值。所选模型能力暂为`vision: null, tools: null`、不可变identity为null，budget仍为null；CDM scope仍为null。未提供的能力 / 数据 / 容量证据继续阻塞，不能将用户选定模型误记为服务验收通过。

```sh
ama regression check --config local_data/regression-step2/site.medai-deepseek-v4-flash.json
ama regression check --config local_data/regression-step2/site.dgx-qwen36.json
```

两个check仍为离线预检，不读取key、不调用模型。阶段5才实现双模型运行编排；sample总量为600个episode，各模型结果独立，模型变化时不与另一个模型的记录直接判定回归。

## 显式离线 prepare

prepare 是有评分数据权限的操作者运行的独立命令，可以读取 targets / eval 规则；不会调用模型、自动抽样、补样或修改源数据。
例如两个初始 sample：

```sh
ama regression prepare --benchmark mimic-cxr --suite sample \
  --source /path/to/findings100-v1/dataset \
  --source-lock datasets/mimic_cxr/findings100-v1.lock.json \
  --manifest /path/to/findings100-v1/transfer-manifest.json \
  --out local_data/regression/mimic-cxr/sample
ama regression prepare --benchmark pathvqa --suite sample \
  --source /path/to/pathvqa-task \
  --source-lock datasets/pathvqa/pr100.lock.json \
  --out local_data/regression/pathvqa/sample
```

输出固定分为：

| 资源 | 内容与身份 | check 的权限 |
|---|---|---|
| 本地 `inputs/` | 标准 dataset.json、所选 episodes.jsonl、原始 instructions.txt 与 input-lock.json，不含图片 | 仅读取这些小型输入文件 |
| NAS `artifact_root` | 原有图像资源根；锁只列本scope的被选图像 | 只按清单读取 / hash 被锁定的图像，不递归 hash 或复制其他图像 |
| 本地 `evaluation/` | 仅 scoring-lock.json；其中固定 NAS targets / eval 的身份和所选targets摘要 | check不读取、不 hash、不遍历；仅校验配置中的 digest 字符串格式 |
| NAS评分文件 | scope显式引用 targets_file / rules_file；不复制至mini | check不读取，不校验；只供准备 / 后续评分进程 |
| 本地 `tools/` | 仅CDM病例 / lab mapping的NAS根引用、文件身份和版本描述；不复制源数据 | check不读取、不调用；Spark工具资源由后续阶段管理 |
| 输出根目录 | 私有 scope.json 和最后生成的 prepared.json 完成标记 | 不作为推理挂载的一部分 |

输入锁绑定 benchmark、suite、version、scorer 标识、原 source lock digest、严格有序 episode IDs、逐例预期 turn IDs，以及全部小型输入文件和所选 NAS 图像 SHA256。它不含评分规则、答案或评分内容 hash。
评分锁单独绑定同一 scope、输入锁 digest、targets 和 eval 文件 digest；不得放入推理挂载。
投影后 dataset.json 仅保留所选 suite 的同序 ID 列表；逻辑图像路径继续使用 `artifacts/...`，匹配标准数据协议。阶段4需只把声明的 NAS 图像资源根以ro挂到容器 `inputs/artifacts`，不把整个含 targets 的 dataset 根挂入推理。
本地Python若没有这个显式artifact挂载，标准runner会报告图像缺失；当前预检不建立挂载、不暗中复制或创建symlink，不能把check通过理解为裸机run的挂载前置已经满足。
后续评分只挂载所需NAS评分文件及小型评分锁，数据组合由阶段4–5实现，当前不提供新的 run/eval 编排。

图像只允许模型已支持的 JPEG / PNG / WebP / GIF，逻辑路径须位于 `artifacts/`，物理文件必须留在显式声明的图像资源根内；拒绝绝对路径、路径穿越、符号链接及评分 / 工具保留文件名。
check 只枚举本地inputs元数据目录项，确保没有混入评分 / 工具文件、外来文件或符号链接；显式artifact挂载点按清单校验，不递归扫描全部NAS资源，不读取兄弟评分 / 工具目录。
本地只写小型元数据和锁，文件设为只读；NAS图像 / targets / eval / cases不复制、不hardlink、不symlink，prepare始终只读源资源。输出目录必须新建，不覆盖旧结果；正常异常及 Ctrl-C 会清理未完成输出。
突然断电 / 强制杀进程后，操作者应把缺少 prepared.json 的输出视为未完成并显式清理后重做。

这些是软件预检及资源组织保证。拥有文件所有权的账户仍可修改权限；容器只读最小挂载、进程身份和 OS 访问隔离留阶段4实测。本阶段不声称已经具备操作系统沙箱。

## 固定 sample 与 full 的来源边界

| 任务 / suite | 明确来源与范围 | prepare 的验证方式 |
|---|---|---|
| CDM sample | 原 open100 interactive，原四病种各25、seed42、无排除；当前原 cohort 未定位 | 需要原 benchmark.json 及由数据负责人核对的 `--source-lock-sha256`；核验协议 / 视图 / 顺序 / 四种精确标签 / 原任务指令 / 病例与初始HPI、实验室mapping对应；不重采样 |
| CXR sample | findings100-v1，100例 / 164图 | 内置 pin 现有公开锁 digest，复核私有 transfer manifest 和全部文件；不重新解析参考报告 |
| PathVQA sample | pr100，49 binary / 51 open | 内置 pin 现有公开锁 digest，复核原来源、输入、评分身份及冻结500池中的固定100 ID |
| CXR full | findings-test-v1，官方 test 中所有 findings-only 合格 study：2138例 / 3506图；原 test3269例，1131缺 findings被排除 | 需要同级 source-lock.json / transfer-manifest.json，验证无ID过滤、无limit、完整合格范围及全部文件；首次制备新的独立输入 / 评分锁 |
| PathVQA full | revision `7568940e604f3e911441b1f6c7aedb5f1c2866bd` 的完整 test6719题 | source.lock.json 与 import_report revision一致，strict_release=true、无limit、完整split计数；使用test而非automedbench_test_500，首次制备独立锁 |
| CDM full | 尚未确认完整评测协议 / 独立锁 | 明确阻塞，不从源interactive2400例推断，不复用sample |

full 调用同一 prepare 命令并显式指定 `--suite full`，CXR source 指向 findings-test-v1/dataset、source-lock 指向其同级 source-lock.json；PathVQA source 使用同一完整导入目录、source-lock 使用仓库 datasets/pathvqa/source.lock.json。
full 的新锁是对此次已导入完整范围的首次冻结，不是已存在的历史 sample 锁，也不证明重新逐字节核验了原始 raw / Parquet 发行物。
CDM 的元数据校验不能独立证明文件来自历史实验，仍依赖原可信 digest；找不到原锁时保持阻塞，不能凭相同 seed 复原并冒充原 cohort。

ROCOv2 / Symptom2Disease 默认禁用。若站点以后显式启用，prepare 要求经人工审核的 `ama-regression-cohort-v1` source lock，显式包含 benchmark、suite、version、scorer、完整有序 episode_ids；没有自动挑选入口，也没有宣称其 full 协议已经确认。
