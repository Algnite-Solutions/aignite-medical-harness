# AMA Harness 接口清单（第三版审核草稿）

**27 个具名工具，7 个功能类，48 个多模态表征条目。** 每个注册名列一次，同名工具的参数差异和来源并列，共对应 41 条注册记录。

## 工具接口

### 病例查询与临床检查

#### `patient_search`

| 字段 | 定义 |
|---|---|
| 调用签名 | `patient_search(identifier=None, given=None, family=None, birth_date=None, offset=0, limit=50)` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | 至少提供 identifier、given、family、birth_date 中的一项。offset 从 0 起，limit 为 1–200。 |
| 处理规则 | 按所给条件同时匹配本地患者，分页返回。 |
| 成功输出 | patients、total、offset、next_offset，以及本页患者的证据 ID。 |
| 失败行为 | 无查询条件或分页范围无效时抛出 ValueError。 |
| 调用示例 | `{"identifier":"DEMO-001","limit":5}` |
| 注册位置 | MedAgentBench · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L545) |
| 实现位置 | MedAgentBench · [`src/ama/importers/medagentbench.py:473 · make_tools.patient_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L473) |
| 源码版本 | `main@8594059` |

#### `patient_information`

| 字段 | 定义 |
|---|---|
| 调用签名 | `patient_information(patient_id)` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | patient_id 取自搜索结果的 Patient.id。 |
| 处理规则 | 在当前患者资料库中按 ID 读取人口学资料。 |
| 成功输出 | 包含 patient 的 JSON，以及该患者记录的 evidence_id。 |
| 失败行为 | 无法解析患者 ID 时，查询失败。 |
| 调用示例 | `{"patient_id":"p-demo"}` |
| 注册位置 | MedAgentBench · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L550) |
| 实现位置 | MedAgentBench · [`src/ama/importers/medagentbench.py:496 · make_tools.patient_information`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L496) |
| 源码版本 | `main@8594059` |

#### `physical_examination`

| 字段 | 定义 |
|---|---|
| 调用签名 | `physical_examination()` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | 无参数；病例由会话绑定。 |
| 处理规则 | 读取当前住院记录的体检文本。 |
| 成功输出 | ToolResult.text 含体检记录，evidence_ids 为 ["physical-examination"]。 |
| 失败行为 | 传入额外参数时参数绑定失败。 |
| 调用示例 | `{}` |
| 注册位置 | MIMIC-CDM · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L285) |
| 实现位置 | MIMIC-CDM · [`src/ama/importers/mimic_cdm.py:240 · make_case_tools.physical_examination`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L240) |
| 源码版本 | `main@8594059` |

#### `laboratory_results`

| 字段 | 定义 |
|---|---|
| 调用签名 | ① `laboratory_results()`<br>② `laboratory_results(patient_id, code=None, after=None, before=None, offset=0, limit=100)` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | MIMIC-CDM 使用当前住院记录。MedAgentBench 必填 patient_id，可指定编码、带时区的起止时间及分页。 |
| 处理规则 | 前者用 itemid 关联检验名称、样本类型和类别，保留原始结果及参考范围；后者按编码、闭区间时间及来源顺序筛选记录。 |
| 成功输出 | 前者返回全部检验、总体及逐项证据 ID；后者返回 patient_id、分页 results 和本页证据 ID。 |
| 失败行为 | 前者拒绝额外参数；后者拒绝逆序时间区间或非法分页。 |
| 调用示例 | MIMIC-CDM：`{}`；MedAgentBench：`{"patient_id":"p-demo","limit":5}` |
| 注册位置 | ① MIMIC-CDM · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L287)<br>② MedAgentBench · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L553) |
| 实现位置 | ① MIMIC-CDM · [`src/ama/importers/mimic_cdm.py:244 · make_case_tools.laboratory_results`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L244)<br>② MedAgentBench · [`src/ama/importers/medagentbench.py:500 · make_tools.laboratory_results`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L500) |
| 源码版本 | `main@8594059` |

#### `microbiology`

| 字段 | 定义 |
|---|---|
| 调用签名 | `microbiology()` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | 无参数；使用当前住院记录。 |
| 处理规则 | 读取已绑定病例的微生物学记录。 |
| 成功输出 | 有记录时返回 results；无记录时返回缺失提示。两者均附 microbiology 证据 ID。 |
| 失败行为 | 空记录走正常返回；传入额外参数会绑定失败。 |
| 调用示例 | `{}` |
| 注册位置 | MIMIC-CDM · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L289) |
| 实现位置 | MIMIC-CDM · [`src/ama/importers/mimic_cdm.py:258 · make_case_tools.microbiology`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L258) |
| 源码版本 | `main@8594059` |

#### `list_imaging`

| 字段 | 定义 |
|---|---|
| 调用签名 | `list_imaging()` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | 无参数；使用当前住院记录。 |
| 处理规则 | 枚举本次住院可查的影像报告，分配 report_id。 |
| 成功输出 | reports 列表，每项含 report_id、modality、region、exam_name。 |
| 失败行为 | 无报告返回空列表；额外参数会绑定失败。 |
| 调用示例 | `{}` |
| 注册位置 | MIMIC-CDM · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L290) |
| 实现位置 | MIMIC-CDM · [`src/ama/importers/mimic_cdm.py:267 · make_case_tools.list_imaging`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L267) |
| 源码版本 | `main@8594059` |

#### `imaging`

| 字段 | 定义 |
|---|---|
| 调用签名 | `imaging(report_id)` |
| 调用方 | 临床任务 Agent，由当前病例绑定工具集提供 |
| 输入 | report_id 必须来自当前病例的报告目录。 |
| 处理规则 | 按 ID 查找单份报告并读取正文。 |
| 成功输出 | 报告正文 text、模态、部位、检查名及与 report_id 对应的证据 ID。 |
| 失败行为 | 未识别的 ID 触发 ValueError。 |
| 调用示例 | `{"report_id":"imaging-1"}` |
| 注册位置 | MIMIC-CDM · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L292) |
| 实现位置 | MIMIC-CDM · [`src/ama/importers/mimic_cdm.py:273 · make_case_tools.imaging`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L273) |
| 源码版本 | `main@8594059` |

### 模拟医嘱与观察记录

#### `submit_order`

| 字段 | 定义 |
|---|---|
| 调用签名 | `submit_order(order)` |
| 调用方 | MedAgentBench 任务 Agent，由对应病例的工具工厂提供 |
| 输入 | order 含患者 ID、代码对象、签发时间、状态和意图。order_type 决定 medication、test 或 referral 的附加字段。 |
| 处理规则 | 按类型校验结构，为该次模拟提交生成序号。 |
| 成功输出 | accepted 回执、simulation=true、原始 order 与 submission_id；该 ID 可供引用。 |
| 失败行为 | 缺少必填字段、时间无时区或子类型结构不匹配时校验失败。 |
| 调用示例 | `{"order":{"order_type":"test","patient_id":"p-demo","code":{"system":"urn:demo","code":"TEST-1"},"authored_at":"2026-01-01T00:00:00Z","status":"active","intent":"order","priority":"stat"}}` |
| 注册位置 | MedAgentBench · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L559) |
| 实现位置 | MedAgentBench · [`src/ama/importers/medagentbench.py:529 · make_tools.submit_order`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L529) |
| 源码版本 | `main@8594059` |

#### `record_observation`

| 字段 | 定义 |
|---|---|
| 调用签名 | `record_observation(observation)` |
| 调用方 | MedAgentBench 任务 Agent，由对应病例的工具工厂提供 |
| 输入 | observation 提供 patient_id、code、value、unit、observed_at、category、status。 |
| 处理规则 | 校验字段、数值及时间，记录一次模拟提交。 |
| 成功输出 | 含原 observation、simulation=true、submission_id 的回执及对应证据 ID。 |
| 失败行为 | 空白文本值、非有限数值或无时区时间会使校验失败。 |
| 调用示例 | `{"observation":{"patient_id":"p-demo","code":"DEMO","value":1,"unit":"1","observed_at":"2026-01-01T00:00:00Z","category":"survey","status":"final"}}` |
| 注册位置 | MedAgentBench · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L564) |
| 实现位置 | MedAgentBench · [`src/ama/importers/medagentbench.py:533 · make_tools.record_observation`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L533) |
| 源码版本 | `main@8594059` |

### 文献、指南与临床试验检索

#### `pubmed_search`

| 字段 | 定义 |
|---|---|
| 调用签名 | `pubmed_search(query, retmax=5, abstract=True)` |
| 调用方 | 显式加载对应医学检索工具的 Agent |
| 输入 | 必填 query，可选返回数量 retmax 与摘要开关 abstract。 |
| 处理规则 | 调用 NCBI E-utilities，按检索得到的 PMID 获取文献资料。 |
| 成功输出 | 文章列表含 PMID、题名、来源和链接，按请求及可得性附摘要。 |
| 失败行为 | 无命中返回空列表；请求或响应解析失败返回 error。 |
| 调用示例 | `{"query":"medical image retrieval","retmax":3}` |
| 注册位置 | fact-info-search-tools · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L442)<br>research/faithful-agent · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L462) |
| 实现位置 | fact-info-search-tools · [`src/ama/medical_tools.py:150 · pubmed_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L150)<br>research/faithful-agent · [`src/ama/medical_tools.py:209 · pubmed_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L209) |
| 源码版本 | `fact-info-search-tools@68e17c6`、`research/faithful-agent@13aeb51` |

#### `paper_fulltext`

| 字段 | 定义 |
|---|---|
| 调用签名 | ① `paper_fulltext(pmcid='', section='', max_chars=None, *, pmid='')`<br>② `paper_fulltext(pmcid, section='', max_chars=20000)` |
| 调用方 | 显式加载对应医学检索工具的 Agent |
| 输入 | 检索分支接受 pmcid 或 pmid 二选一，可选章节和字符预算；faithful 分支要求 pmcid。 |
| 处理规则 | 解析文章标识，读取可访问的全文 XML，并按章节选择文本。 |
| 成功输出 | 篇目标识、可用章节和选定文本；输出受字符预算约束。 |
| 失败行为 | 标识格式错误被拒绝；找不到章节时返回 error 和可用章节。 |
| 调用示例 | `{"pmcid":"PMC7092803","section":"Methods"}` |
| 注册位置 | ① fact-info-search-tools · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L487)<br>② research/faithful-agent · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L472) |
| 实现位置 | ① fact-info-search-tools · [`src/ama/medical_tools.py:288 · paper_fulltext`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L288)<br>② research/faithful-agent · [`src/ama/medical_tools.py:330 · paper_fulltext`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L330) |
| 源码版本 | `fact-info-search-tools@68e17c6`、`research/faithful-agent@13aeb51` |

#### `guideline_search`

| 字段 | 定义 |
|---|---|
| 调用签名 | `guideline_search(query, max_results=5, live=True, *, population='', subtype='', intent='', year_to=None, search_expression='', include_fulltext=True)` |
| 调用方 | 显式加载对应医学检索工具的 Agent |
| 输入 | 必填 query，可选人群、亚型、意图、截止年和结果上限等过滤条件。 |
| 处理规则 | 检索本地指南索引；live 开启时合并在线来源，并按主题及适用性排序。 |
| 成功输出 | 指南或共识的匹配结果，包含来源；部分来源失败时可连同 results 返回 error。 |
| 失败行为 | 无效人群或开关值会被拒绝。 |
| 调用示例 | `{"query":"diabetes","population":"adult","live":false,"max_results":3}` |
| 注册位置 | fact-info-search-tools · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L468) |
| 实现位置 | fact-info-search-tools · [`src/ama/medical_tools.py:192 · guideline_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L192) |
| 源码版本 | `fact-info-search-tools@68e17c6` |

#### `clinical_trial_search`

| 字段 | 定义 |
|---|---|
| 调用签名 | `clinical_trial_search(condition, intervention='', status='', max_results=5)` |
| 调用方 | 显式加载对应医学检索工具的 Agent |
| 输入 | 必填 condition，可选干预名称、招募状态与结果上限。 |
| 处理规则 | 查询 ClinicalTrials.gov，抽取试验标识、设计与状态等字段。 |
| 成功输出 | 试验记录列表，含 NCT 标识、标题、状态和来源链接。 |
| 失败行为 | 不支持的状态值报错；在线请求失败返回 error。 |
| 调用示例 | `{"condition":"diabetes","status":"RECRUITING","max_results":3}` |
| 注册位置 | fact-info-search-tools · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L500)<br>research/faithful-agent · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L484) |
| 实现位置 | fact-info-search-tools · [`src/ama/medical_tools.py:388 · clinical_trial_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/medical_tools.py#L388)<br>research/faithful-agent · [`src/ama/medical_tools.py:395 · clinical_trial_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L395) |
| 源码版本 | `fact-info-search-tools@68e17c6`、`research/faithful-agent@13aeb51` |

`research/faithful-agent` 将三项文献与试验检索定义保存在 `RETRIEVAL_TOOLS`；默认工厂加载视觉专家。[`make_tools`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/medical_tools.py#L499)

### 影像分析与相似病例检索

#### `analyze_images`

| 字段 | 定义 |
|---|---|
| 调用签名 | `analyze_images(query, image_ids)` |
| 调用方 | 诊断 Agent，由当前影像工具配置提供 |
| 输入 | query 和已释放的 image_ids。多图版允许 1–49 个 PNG/JPEG ID；单图版只接受一个 ID。 |
| 处理规则 | 按 ID 找到当前可见图像，调用视觉专家；多图版复用相同请求的缓存。 |
| 成功输出 | ToolResult 中的观察文本、图像来源 ID；具体元数据随版本而异。 |
| 失败行为 | 未释放的 ID、重复 ID 或超出数量范围会报错。 |
| 调用示例 | `{"query":"比较两幅图像的构图。","image_ids":["image-1","image-2"]}`（多图版） |
| 注册位置 | 多图（1–49 个 ID） · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/image_analysis_tools.py#L112)<br>单图（1 个 ID） · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L212) |
| 实现位置 | 多图（1–49 个 ID） · [`src/ama/image_analysis_tools.py:50 · ImageAnalyzer.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/image_analysis_tools.py#L50)<br>单图（1 个 ID） · [`src/ama/image_analysis_tools.py:75 · ImageAnalyzer.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L75) |
| 源码版本 | `fact-info-search-tools@68e17c6`、`research/faithful-agent@13aeb51` |

#### `image_expert_with_confidence`

| 字段 | 定义 |
|---|---|
| 调用签名 | `image_expert_with_confidence(query, image_ids)` |
| 调用方 | 诊断 Agent，由当前影像工具配置提供 |
| 输入 | query 和只含一个已释放图像 ID 的数组。 |
| 处理规则 | 客户端保留 query 作为本次调用的上下文。SII 请求传入图像及可用模态标签，服务使用固定的单图描述提示。 |
| 成功输出 | 图像观察、来源 ID 及可得的置信度；置信度可能为空。 |
| 失败行为 | 服务失败或返回身份校验失败时产生错误结果。 |
| 调用示例 | `{"query":"描述图中可见结构。","image_ids":["image-1"]}` |
| 注册位置 | 单图与置信度 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L199) |
| 实现位置 | 单图与置信度 · [`src/ama/image_analysis_tools.py:75 · ImageAnalyzer.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L75) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### `read_mri`

| 字段 | 定义 |
|---|---|
| 调用签名 | `read_mri(sequence, question, slices=16)` |
| 调用方 | 诊断 Agent，由当前影像工具配置提供 |
| 输入 | sequence 须绑定到当前病例；question 为 1–2000 字符；slices 为 1–32 的整数，默认 16。case_id 由运行时注入。 |
| 处理规则 | 请求 MRI 后端，从序列中抽取切片，将切片和索引交给 MedGemma。 |
| 成功输出 | ToolResult.text 为 Observation JSON，包含 raw_answer、model_revision、indices 和来源；evidence_ids 含本次观察 ID。coverage 为 sampled_axial_slices_only。 |
| 失败行为 | 未绑定的序列触发 ValueError；后端请求或响应校验失败返回 mri_call_failed。 |
| 调用示例 | `{"sequence":"T2","question":"描述所采样切片上的可见表现。","slices":8}`（假设 T2 已绑定） |
| 注册位置 | cwb/medgemma-mri-tool · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/src/ama/medgemma_mri_tools.py#L48) |
| 实现位置 | cwb/medgemma-mri-tool · [`src/ama/medgemma_mri_tools.py:22 · make_tools.read_mri`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/src/ama/medgemma_mri_tools.py#L22)<br>后端执行 · [`examples/medgemma_backend/engine.py:14 · Engine.read`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/examples/medgemma_backend/engine.py#L14) |
| 源码版本 | `cwb/medgemma-mri-tool@7ba694e` |

#### `image_search`

| 字段 | 定义 |
|---|---|
| 调用签名 | ① `image_search(image_path, top_k=5, dataset=None, modality=None)`<br>② `image_search(image_id, top_k=5, dataset=None, modality=None)`<br>③ `image_search(image_id, **kwargs)` |
| 调用方 | 诊断 Agent，由当前影像工具配置提供 |
| 输入 | 提供服务器预登记路径或本病例 image_id。top_k 为 1–10；dataset 和 modality 可选。 |
| 处理规则 | 绑定版把 ID 解析为服务端路径，再检索相似训练影像；包装版从 schema 中移除运行配置固定的参数。 |
| 成功输出 | 匹配的参考项及原始报告、标签或问答等可用注释，附来源与检索证据 ID。 |
| 失败行为 | 未绑定 ID、无效过滤条件、远程响应校验失败均有错误反馈。 |
| 调用示例 | `{"image_id":"image-1","top_k":3}`（病例绑定且 top_k 未固定） |
| 注册位置 | ① 服务端图像路径 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/image_search_tools.py#L250)<br>② 病例图像 ID · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/image_search_tools.py#L338)<br>③ 运行配置固定参数 · [固定参数从 schema 移除](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/retrieval.py#L65) |
| 实现位置 | ① 服务端图像路径 · [`src/ama/image_search_tools.py:206 · image_search`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/image_search_tools.py#L206)<br>② 病例图像 ID · [`src/ama/image_search_tools.py:328 · make_tools.search_observation`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/image_search_tools.py#L328)<br>③ 运行配置固定参数 · [`src/ama/retrieval.py:58 · configure_retrieval.invoke`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/retrieval.py#L58) |
| 源码版本 | `image-search@19f977b` |

固定参数模式下，`kwargs` 仅包含本次未固定的 `top_k`、`dataset`、`modality`。

### 科研委托与结果提交

#### `research_run`

| 字段 | 定义 |
|---|---|
| 调用签名 | `research_run(question)` |
| 调用方 | 诊断 Agent，经 EpisodeResearch.compose 注册 |
| 输入 | question 为 1–16000 字符，每病例最多发起一次研究任务。 |
| 处理规则 | 诊断 Agent 委托独立研究会话，等待子 Agent 封存提交。 |
| 成功输出 | 成功时返回封存的研究发现和可引用证据 ID。 |
| 失败行为 | 重复尝试返回 research_already_attempted；未产生有效提交时返回失败结果。 |
| 调用示例 | `{"question":"汇总已释放表格中的缺失字段。"}` |
| 注册位置 | AMA 研究运行时 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L507) |
| 实现位置 | AMA 研究运行时 · [`src/ama/research/session.py:512 · EpisodeResearch.run`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L512) |
| 源码版本 | `main@8594059` |

#### `research_submit`

| 字段 | 定义 |
|---|---|
| 调用签名 | `research_submit(path)` |
| 调用方 | 研究子 Agent |
| 输入 | path 指向当前研究工作区的提交文件。 |
| 处理规则 | 校验提交及所引材料，封存工作产物并结束本次研究。 |
| 成功输出 | 返回 status=sealed 和 evidence_id；父 Agent 可在研究成功后引用。 |
| 失败行为 | 已封存、提交内容非法或缺少本协议要求的分析记录时失败。 |
| 调用示例 | `{"path":"/work/findings.json"}` |
| 注册位置 | AMA 研究运行时 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L372) |
| 实现位置 | AMA 研究运行时 · [`src/ama/research/session.py:285 · ResearchSession.submit`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L285) |
| 源码版本 | `main@8594059` |

### 科研沙箱与文件操作

#### `sandbox_exec`

| 字段 | 定义 |
|---|---|
| 调用签名 | ① `sandbox_exec(command)`<br>② `sandbox_exec(command=None, program=None, inputs=None, pointers=None)` |
| 调用方 | 研究子 Agent 或 HCC MCP 客户端，按下面所列运行协议调用 |
| 输入 | 标准和 MCP 接受 command；溯源版另接受 program、inputs、pointers，与 command 二选一。 |
| 处理规则 | 在隔离工作区执行命令，溯源模式还可把程序输出的指定字段绑定到证据。 |
| 成功输出 | 命令结果含退出码及受限输出；跟踪模式可返回 execution_id 和字段证据。MCP 另附预算。 |
| 失败行为 | 预算耗尽、命令超限或混用两组参数时失败。 |
| 调用示例 | `{"command":"pwd"}` |
| 注册位置 | ① AMA 研究运行时 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L366)<br>② 证据溯源 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L428)<br>① HCC MCP · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_sandbox.py#L26) |
| 实现位置 | ① AMA 研究运行时 · [`src/ama/research/session.py:279 · ResearchSession.execute`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L279)<br>② 证据溯源 · [`src/ama/evidence/research_tools.py:77 · ResearchSources.execute`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/research_tools.py#L77)<br>① HCC MCP · [`src/ama/research/runtime.py:260 · DockerRuntime.execute`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/research/runtime.py#L260) |
| 源码版本 | `main@8594059`、`feature/multi-agent-grounding@60872b2`、`codex/hcc-prognosis-dataset@de41c80` |

#### `sandbox_read_file`

| 字段 | 定义 |
|---|---|
| 调用签名 | `sandbox_read_file(path, offset=0, limit=65536)` |
| 调用方 | 研究子 Agent 或 HCC MCP 客户端，按下面所列运行协议调用 |
| 输入 | path 指向允许的文件；offset 为字节偏移；limit 默认为 65536 字节。 |
| 处理规则 | 从指定偏移读取受限长度的 UTF-8 文本。 |
| 成功输出 | text、bytes_read、size、offset、truncated；MCP 版本另附预算。 |
| 失败行为 | limit 越界、路径越界或文件不可读时失败。 |
| 调用示例 | `{"path":"/input/context.json","offset":0,"limit":256}` |
| 注册位置 | AMA 研究运行时 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L368)<br>证据溯源 · [开启证据记录时](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L407)<br>HCC MCP · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_sandbox.py#L22) |
| 实现位置 | AMA 研究运行时 · [`src/ama/research/runtime.py:233 · DockerRuntime.read`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/runtime.py#L233)<br>证据溯源 · [`src/ama/research/session.py:301 · ResearchSession.read`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L301)<br>HCC MCP · [`src/ama/research/runtime.py:234 · DockerRuntime.read`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/research/runtime.py#L234) |
| 源码版本 | `main@8594059`、`feature/multi-agent-grounding@60872b2`、`codex/hcc-prognosis-dataset@de41c80` |

#### `sandbox_write_file`

| 字段 | 定义 |
|---|---|
| 调用签名 | `sandbox_write_file(path, text)` |
| 调用方 | 研究子 Agent 或 HCC MCP 客户端，按下面所列运行协议调用 |
| 输入 | path 为 /work 下的目标，text 为 UTF-8 文本。 |
| 处理规则 | 把文本写入获准的工作区。 |
| 成功输出 | 确认写入的 path 和字节数 bytes；MCP 版本另附预算。 |
| 失败行为 | 禁止写入位置或非文本输入会被拒绝。 |
| 调用示例 | `{"path":"/work/note.txt","text":"sample"}` |
| 注册位置 | AMA 研究运行时 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L371)<br>HCC MCP · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_sandbox.py#L24) |
| 实现位置 | AMA 研究运行时 · [`src/ama/research/runtime.py:246 · DockerRuntime.write`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/runtime.py#L246)<br>HCC MCP · [`src/ama/research/runtime.py:247 · DockerRuntime.write`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/research/runtime.py#L247) |
| 源码版本 | `main@8594059`、`codex/hcc-prognosis-dataset@de41c80` |

#### `sandbox_budget`

| 字段 | 定义 |
|---|---|
| 调用签名 | `sandbox_budget()` |
| 调用方 | HCC MCP 客户端 |
| 输入 | 无参数；绑定当前 HCC 科研会话。 |
| 处理规则 | 读取运行时命令计数及截止时间，扣除清理预留时间。 |
| 成功输出 | 已用、上限及剩余命令数，可用秒数、单命令时限和清理预留秒数。 |
| 失败行为 | 截止时间已过时，MCP 分发层返回错误。 |
| 调用示例 | `{}` |
| 注册位置 | HCC MCP · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_sandbox.py#L28) |
| 实现位置 | HCC MCP · [`src/ama/hcc_sandbox.py:44 · Adapter.budget`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_sandbox.py#L44) |
| 源码版本 | `codex/hcc-prognosis-dataset@de41c80` |

### 结构化证据读取与诊断复核

#### `research_read_fields`

| 字段 | 定义 |
|---|---|
| 调用签名 | `research_read_fields(path, fields)` |
| 调用方 | 研究子 Agent |
| 输入 | path 对应工作区清单中已暂存的 JSON/JSONL 文件；fields 含 1–16 个 pointer，JSONL 另给从 1 起的 row。 |
| 处理规则 | 逐个解析指针，将字段值与原始位置绑定。 |
| 成功输出 | 所选值、证据 ID 与来源映射。 |
| 失败行为 | 行号、指针或字段数量非法，或输出过大时失败。 |
| 调用示例 | `{"path":"/input/cohort/target.json","fields":[{"pointer":"/id"}]}` |
| 注册位置 | 证据溯源 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L435) |
| 实现位置 | 证据溯源 · [`src/ama/evidence/research_tools.py:39 · ResearchSources.read_fields`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/research_tools.py#L39) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### `research_read_pdf`

| 字段 | 定义 |
|---|---|
| 调用签名 | `research_read_pdf(path, page, start=0)` |
| 调用方 | 研究子 Agent |
| 输入 | path 对应工作区清单中已暂存的 PDF，page 从 1 起；start 为从 0 起的句子索引。 |
| 处理规则 | 解析该页文字层，从 start 起最多返回 8 个句子，每个句子保留页内字符范围。 |
| 成功输出 | page、sentences 和续读位置 next_start，以及句子证据 ID。 |
| 失败行为 | 解析失败返回 pdf_parse_failed；页内没有文字层时返回 pdf_mapping_unavailable。 |
| 调用示例 | `{"path":"/input/cohort/reference.pdf","page":1,"start":0}` |
| 注册位置 | 证据溯源 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L438) |
| 实现位置 | 证据溯源 · [`src/ama/evidence/research_tools.py:131 · ResearchSources.read_pdf`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/research_tools.py#L131) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### `record_claims`

| 字段 | 定义 |
|---|---|
| 调用签名 | `record_claims(claims)` |
| 调用方 | 开启证据记录的诊断 Agent 与研究子 Agent |
| 输入 | claims 为判断列表，每条关联所引用的 evidence_ids。 |
| 处理规则 | 校验每项判断的结构，记录判断文本和调用者提供的证据 ID。此处只检查 ID 是非空字符串，允许空列表。 |
| 成功输出 | ToolResult.text 包含 recorded，值为已记录判断数。 |
| 失败行为 | 字段缺失或多余、判断文本为空、evidence_ids 类型错误或其中含空白 ID 时记录 invalid_claims 并抛出 ValueError。 |
| 调用示例 | `{"claims":[{"claim":"材料中列有该字段。","evidence_ids":["E1"]}]}`（假设 E1 已释放） |
| 注册位置 | 证据溯源 · [注册](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/ledger.py#L251) |
| 实现位置 | 证据溯源 · [`src/ama/evidence/ledger.py:247 · EvidenceLane.record_claims_tool.record_claims`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/ledger.py#L247) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### `EvidenceAggregator`

| 字段 | 定义 |
|---|---|
| 调用签名 | ① `EvidenceAggregator(hypotheses, evidence_list)`<br>② `EvidenceAggregator(hypotheses, evidence_ids)`<br>③ `EvidenceAggregator(evidence_ids)` |
| 调用方 | 启用对应聚合实验的 Web 会话 Agent |
| 输入 | 证据融合版接受 hypotheses 和 evidence_list；可靠性版接受 hypotheses 和 evidence_ids；诊断复核版只接受 evidence_ids。 |
| 处理规则 | 按实验应用绑定的处理器请求聚合服务，使用会话中已有的证据信息。 |
| 成功输出 | 按版本返回假设聚合结果、可靠性评估或完整答案的排序与诊断复核；保留请求及服务响应元数据。 |
| 失败行为 | 服务拒绝或不可达时返回该版本的错误类别，如 aggregation_unavailable 或 diagnostic_review_unavailable。 |
| 调用示例 | `{"evidence_ids":["E1","E2"]}`（诊断复核版） |
| 注册位置 | ① 证据融合 · [定义](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/evidence_aggregation_tools.py#L105) · [挂载](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/evidence_aggregation_tools.py#L150)<br>② 可靠性聚合 · [定义](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/reliability_aggregation_tools.py#L50) · [挂载](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/reliability_aggregation_tools.py#L74)<br>③ 诊断复核（MBR） · [定义](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/answer_mbr_tools.py#L34) · [挂载](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/answer_mbr_tools.py#L54) |
| 实现位置 | ① 证据融合 · [`src/ama/evidence_aggregation_tools.py:72 · make_evidence_aggregator.fuse`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/evidence_aggregation_tools.py#L72)<br>② 可靠性聚合 · [`src/ama/reliability_aggregation_tools.py:11 · make_reliability_tool.aggregate`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/reliability_aggregation_tools.py#L11)<br>③ 诊断复核（MBR） · [`src/ama/answer_mbr_tools.py:10 · make_answer_mbr_tool.assess`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/answer_mbr_tools.py#L10) |
| 源码版本 | `research/faithful-agent@13aeb51` |

`record_claims` 共用的两个挂载位置为[主 Agent](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L593)、[研究子 Agent](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/research/session.py#L441)。


## 工具加载、协议与动态绑定

| 入口 | 源码 |
|---|---|
| 本地模块优先调用 `make_tools(dataset_dir, episode_id)`，否则取 `TOOLS` | [`tools:156`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/tools.py#L156) |
| `Tool.definition()` 导出函数 schema | [`tools:92`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/tools.py#L92) |
| `Agent.tools` 按名称注册实例 | [`agent:22`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/agent.py#L22) |
| `Agent.chat()` 按模型请求的 name、arguments、call_id 分发 | [`agent:130`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/agent.py#L130) |
| `Tool.invoke_call(arguments, call_id) → invoke(arguments) → handler(**args)` | [`tools:96`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/tools.py#L96) |
| `REGISTRY` 声明 benchmark 工具名、模块及所需数据 | [`catalog:28`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/catalog.py#L28) |
| `CDMAdapter.open()` 为远程病例绑定同一组 MIMIC-CDM 工具 | [`data:75`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/data.py#L75) |
| `tool_specs(tools)` 导出远程能力表 | [`protocol:137`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/protocol.py#L137) |
| `RemoteSession` 按服务公布的每个 spec 创建 `RemoteTool` | [`client:160`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/client.py#L160) |
| `POST /v1/sessions/{id}/calls` 按名称转给已绑定 handler | [`service:234`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/service.py#L234) |
| `ObservedTool.invoke_call()` 包装原诊断工具 | [`session:438`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/session.py#L438) |
| `prefetch_references()` 复用已有影像检索工具 | [`retrieval:82`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/retrieval.py#L82) |
| `EvidenceRegistry.wrap()` 包装视觉工具 handler 并记录证据 | [`evidence_aggregation_tools:35`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/evidence_aggregation_tools.py#L35) |
| `local_guidelines()` 与 `rank_guidelines()` 支持指南检索 | [`guideline_retrieval:64`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/guideline_retrieval.py#L64) |

**MedAgentBench 的文本动作协议**

| 模型动作 | 执行位置 |
|---|---|
| `GET <FHIR URL>` | [FHIR.action](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web_medagentbench.py#L110) |
| `POST <FHIR URL> + JSON（模拟提交）` | [FHIR.action](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web_medagentbench.py#L116) |
| `FINISH(答案)` | [FHIR.action](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web_medagentbench.py#L125) |

上述动作由实验 Web 环境解析。远程会话、HTTP 路由、文本动作和通用包装器均单独列示。

## 多模态表征接口

### 可见证据、消息与远程传输

#### 文本／文件引用 → 按轮次组织的 Evidence

| 字段 | 定义 |
|---|---|
| 实现签名 | `Evidence`（数据类型）<br>`Turn`（数据类型） |
| 调用方 | 数据集加载器 |
| 输入 | 文本／文件引用 |
| 转换规则 | Evidence 用 id 绑定 text 或 file，Turn 按列表顺序携带本轮可见证据。 |
| 成功输出 | 按轮次组织的 Evidence |
| 失败行为 | 二者均未提供时 Evidence 校验失败；显式传入空白可选字段也会失败。 |
| 转换示例 | {"id":"t1","evidence":[{"id":"e1","text":"示例记录"}]} → 含一条证据的 Turn |
| 实现位置 | [`src/ama/data.py:47 · Evidence`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L47)<br>[`src/ama/data.py:69 · Turn`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L69) |
| 源码版本 | `main@8594059` |

#### 本轮 observation、证据文本与文件 → 消息片段

| 字段 | 定义 |
|---|---|
| 实现签名 | `render(turn, folder)` |
| 调用方 | 主线实验执行器 |
| 输入 | 本轮 observation、证据文本与文件 |
| 转换规则 | 先写轮次标识和观察，再逐条写证据标识、文本和文件内容。 白名单图像按 MIME 分派，其余文件按 UTF-8 读取。 |
| 成功输出 | 消息片段 |
| 失败行为 | 文件缺失或非图像文件无法按 UTF-8 读取时，渲染失败。 |
| 转换示例 | e1.file 为 scan.png → 输出含 e1 标签及一个图像片段 |
| 实现位置 | [`src/ama/runner.py:62 · render`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/runner.py#L62) |
| 源码版本 | `main@8594059` |

#### JPEG、PNG、WebP、GIF 路径与文本 → 内部 image／text 片段

| 字段 | 定义 |
|---|---|
| 实现签名 | `image(path)`<br>`content(value)` |
| 调用方 | 消息构造器 |
| 输入 | JPEG、PNG、WebP、GIF 路径与文本 |
| 转换规则 | 展开并解析文件路径；混合列表中的字符串规范化为 text 片段。 |
| 成功输出 | 单个路径由 image() 转为含 type 和绝对路径的字典；content() 对纯文本直接返回字符串，对混合内容返回有序片段列表。 |
| 失败行为 | 图片不存在、MIME 类型不支持或消息片段类型未知时抛出 ValueError。 |
| 转换示例 | content(["查看图像", image(path)]) → 两个有序片段 |
| 实现位置 | [`src/ama/model.py:61 · image`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/model.py#L61)<br>[`src/ama/model.py:71 · content`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/model.py#L71) |
| 源码版本 | `main@8594059` |

#### 内部图像路径 → Chat Completions 的 image_url（base64 data URL）

| 字段 | 定义 |
|---|---|
| 实现签名 | `wire_messages(history)` |
| 调用方 | Model.complete 与 Responses 请求转换器 |
| 输入 | 内部图像路径 |
| 转换规则 | 发送前读取图像字节，按 MIME 编成 data URL，保留消息顺序与角色。 |
| 成功输出 | Chat Completions 的 image_url（base64 data URL） |
| 失败行为 | 文件在发送前已失效时，读取文件失败。 |
| 转换示例 | PNG 路径 → image_url.url 以 data:image/png;base64, 开头 |
| 实现位置 | [`src/ama/model.py:89 · wire_messages`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/model.py#L89) |
| 源码版本 | `main@8594059` |

#### 混合消息 → Responses 的 input_text、input_image 和 function_call_output

| 字段 | 定义 |
|---|---|
| 实现签名 | `response_input(history)` |
| 调用方 | ResponsesModel.complete |
| 输入 | 混合消息 |
| 转换规则 | 将文本与图像转换为 Responses 内容块，工具结果按 call_id 配对；复用已保存的 Responses 输出项。 |
| 成功输出 | Responses 的 input_text、input_image 和 function_call_output |
| 失败行为 | 不支持的内容块触发 ModelError。 |
| 转换示例 | tool_call_id=c1 的工具消息 → call_id=c1 的 function_call_output |
| 实现位置 | [`src/ama/responses_model.py:19 · response_input`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/responses_model.py#L19) |
| 源码版本 | `main@8594059` |

#### handler 输出 → 文本、图像路径、evidence_ids 与执行状态

| 字段 | 定义 |
|---|---|
| 实现签名 | `ToolResult`（数据类型） |
| 调用方 | 本地工具处理函数和 Tool.invoke |
| 输入 | handler 输出 |
| 转换规则 | 用 text、images、evidence_ids、status、error 承载结果；调用层规范化图像路径并校验状态。 |
| 成功输出 | 文本、图像路径、evidence_ids 与执行状态 |
| 失败行为 | 构造器本身是数据类；调用层拒绝错误状态同时释放图像或证据。 |
| 转换示例 | ToolResult(text="已读取", evidence_ids=["e1"]) |
| 实现位置 | [`src/ama/tools.py:77 · ToolResult`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/tools.py#L77) |
| 源码版本 | `main@8594059` |

#### 工具返回的图像 → 关联原调用的图像消息

| 字段 | 定义 |
|---|---|
| 实现签名 | `Agent.chat(message)` |
| 调用方 | 运行或交互会话 |
| 输入 | 工具返回的图像 |
| 转换规则 | 把图像附件与原调用 ID 配对，并在同批工具消息之后追加图像消息。 |
| 成功输出 | 图像进入消息历史，带原调用标识；chat 最终返回模型回复文本。 |
| 失败行为 | 已停止的会话不能继续；模型调用预算耗尽时抛出 CallLimitExceeded。 |
| 转换示例 | 工具 c1 返回 scan.png → 后续图像消息中保留 c1 |
| 实现位置 | [`src/ama/agent.py:44 · Agent.chat`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/agent.py#L44) |
| 源码版本 | `main@8594059` |

#### 带 evidence_id、MIME、摘要的 base64 图像 → 校验后的字节

| 字段 | 定义 |
|---|---|
| 实现签名 | `ImageContent.decode()` |
| 调用方 | 远程工具客户端与服务端 |
| 输入 | 带 evidence_id、MIME、摘要的 base64 图像 |
| 转换规则 | 核对编码、摘要、图像解码及协议限制，再交付字节。 |
| 成功输出 | 原始图像字节。 |
| 失败行为 | 无法解码、格式不符或摘要不符时触发 image_invalid。 |
| 转换示例 | 带正确 SHA-256 的 PNG 载荷 → 原始 PNG 字节 |
| 实现位置 | [`src/ama/remote_tools/protocol.py:45 · ImageContent.decode`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/protocol.py#L45) |
| 源码版本 | `main@8594059` |

#### 本轮图像 → 远程证据载荷

| 字段 | 定义 |
|---|---|
| 实现签名 | `RemoteSession.release(turn, dataset_directory)`<br>`RemoteSession.call(call_id, name, arguments)` |
| 调用方 | 运行器与远程工具代理 |
| 输入 | release() 接收 turn 与数据集目录。call() 接收 call_id、工具名和参数。 |
| 转换规则 | release 提交轮次及可见证据；call 核对返回与请求的绑定，写入本次运行的图像缓存。 |
| 成功输出 | release() 发送证据载荷、核对确认响应并更新 turn_id，返回 None。call() 返回 ToolResult，images 引用本地缓存路径。 |
| 失败行为 | 响应配对失败、图像数量超限或结果无效时记录协议错误。 |
| 转换示例 | 工具返回 e1 及其图像 → ToolResult 中引用本地缓存路径 |
| 实现位置 | [`src/ama/remote_tools/client.py:182 · RemoteSession.release`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/client.py#L182)<br>[`src/ama/remote_tools/client.py:209 · RemoteSession.call`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/client.py#L209) |
| 源码版本 | `main@8594059` |

#### 已释放病例材料、工具文本与图像 → 研究工作区文件和 context.json

| 字段 | 定义 |
|---|---|
| 实现签名 | `ResearchContextProvider.release(turn)`<br>`ResearchContextProvider.diagnostic_result(name, result)`<br>`ResearchContextProvider.materialize(destination, check_deadline=None)` |
| 调用方 | 科研委托控制器 |
| 输入 | 已释放病例材料、工具文本与图像 |
| 转换规则 | 累积已释放材料，为引用文件分配工作区名称；materialize 固化实际输入。 |
| 成功输出 | 研究工作区文件和 context.json |
| 失败行为 | 尚未释放观察或配置输入的摘要不符时，准备工作区失败。 |
| 转换示例 | 当前轮次 e1 带图片 → context.json 引用 /input/resources/ 下的文件 |
| 实现位置 | [`src/ama/research/context.py:20 · ResearchContextProvider.release`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/context.py#L20)<br>[`src/ama/research/context.py:33 · ResearchContextProvider.diagnostic_result`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/context.py#L33)<br>[`src/ama/research/context.py:44 · ResearchContextProvider.materialize`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/research/context.py#L44) |
| 源码版本 | `main@8594059` |

### 数据集图像与结构化病例

#### 放射学图像 → 单图病例

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_rocov2(source, out, split='test', limit=None, ids=None)` |
| 调用方 | ROCOv2 导入器 |
| 输入 | 放射学图像 |
| 转换规则 | 按来源 split 和图像 ID 对齐图像、说明及标签，生成可见病例并另存评分目标。 |
| 成功输出 | 单图病例。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | split 不合法或缺少要求的源文件时终止。 |
| 转换示例 | 选中一个测试图像 ID → 一个病例及其图像文件引用 |
| 实现位置 | [`src/ama/importers/rocov2.py:50 · import_rocov2`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/rocov2.py#L50) |
| 源码版本 | `main@8594059` |

#### 胸片 JPG、表格、报告 → 可导入的研究资料

| 字段 | 定义 |
|---|---|
| 实现签名 | `prepare_raw(source, out, split='validate', limit=3, study_ids=None, *, report_mode='findings-impression')` |
| 调用方 | MIMIC-CXR 数据准备脚本 |
| 输入 | 胸片 JPG、表格、报告 |
| 转换规则 | 按患者、study、图像 ID 联结 split、元数据、报告和胸片，写出准备清单与文件。 |
| 成功输出 | 可导入的研究资料。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | study 的患者或 split 冲突、输出已存在时失败。 |
| 转换示例 | 同一 study 的两张 JPG → 同一组下的两个图像条目 |
| 实现位置 | [`src/ama/importers/mimic_cxr_raw.py:28 · prepare_raw`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cxr_raw.py#L28) |
| 源码版本 | `main@8594059` |

#### 同一 study 的胸片与报告 → 多图病例与评测数据

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_mimic_cxr(source, out, split='validate', limit=None, ids=None, *, report_mode='findings-impression')`<br>`reuse_mimic_cxr(source, out, split='test', limit=None, *, report_mode='findings-only', ids=None)` |
| 调用方 | MIMIC-CXR 导入及复用入口 |
| 输入 | 同一 study 的胸片与报告 |
| 转换规则 | 按 study 组图，依 report_mode 选择 findings 或 findings 与 impression 作为评分字段。 |
| 成功输出 | 多图病例与评测数据。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 非法 split、非正 limit 或已有目标目录会使相关导入失败。 |
| 转换示例 | 同次检查两张胸片 → 一个含两个图像证据的病例 |
| 实现位置 | [`src/ama/importers/mimic_cxr.py:125 · import_mimic_cxr`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cxr.py#L125)<br>[`src/ama/importers/mimic_cxr.py:236 · reuse_mimic_cxr`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cxr.py#L236) |
| 源码版本 | `main@8594059` |

#### 报告节标题 → 文本字段

| 字段 | 定义 |
|---|---|
| 实现签名 | `parse_sections(text)`<br>`decode_image(path)` |
| 调用方 | 胸片报告导入器 |
| 输入 | parse_sections() 接收整份报告文本；decode_image() 接收胸片文件路径。 |
| 转换规则 | 按显式节标题提取正文，合并重复章节；图像检查单独以 Pillow 实际解码 JPEG。 |
| 成功输出 | parse_sections() 返回 findings、impression 文本字段。decode_image() 成功解码 JPEG 后返回 None。 |
| 失败行为 | 缺失报告节保留空文本；图像并非 JPEG 时 decode_image 抛出 ValueError。 |
| 转换示例 | FINDINGS: example → findings 字段为 example |
| 实现位置 | [`src/ama/importers/mimic_cxr.py:48 · parse_sections`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cxr.py#L48)<br>[`src/ama/importers/mimic_cxr.py:74 · decode_image`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cxr.py#L74) |
| 源码版本 | `main@8594059` |

#### 病理图像与问答 → 图像证据与评测记录

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_pathvqa(source, out, *, limit_per_split=None, benchmark_count=500, source_lock=SOURCE_LOCK)` |
| 调用方 | PathVQA 导入器 |
| 输入 | 病理图像与问答 |
| 转换规则 | 按锁定快照读取图像与问答，将问题、图像和答案分别写入可见及评分文件。 |
| 成功输出 | 图像证据与评测记录。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 输出目录已存在或 split 限制无效时终止。 |
| 转换示例 | 病理图像及一个开放问题 → 一个可见问题和对应评分目标 |
| 实现位置 | [`src/ama/importers/pathvqa.py:92 · import_pathvqa`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/pathvqa.py#L92) |
| 源码版本 | `main@8594059` |

#### 医学图像与英文问答 → 图像证据与评测记录

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_slake(source, out, *, source_lock=SOURCE_LOCK)` |
| 调用方 | SLAKE 导入器 |
| 输入 | 医学图像与英文问答 |
| 转换规则 | 按来源锁读取英文问答及关联图像，生成病例、目标与导入报告。 |
| 成功输出 | 图像证据与评测记录。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 已有输出目录或导入后数据集校验失败时终止。 |
| 转换示例 | 关联图像的英文 CLOSED 问题 → 图像证据与目标答案 |
| 实现位置 | [`src/ama/importers/slake.py:54 · import_slake`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/slake.py#L54) |
| 源码版本 | `main@8594059` |

#### 放射学图像与问答 → 图像证据与评测记录

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_vqa_rad(source, out, *, subset='full', smoke_count=8, seed=42)` |
| 调用方 | VQA-RAD 导入器 |
| 输入 | 放射学图像与问答 |
| 转换规则 | 读取来源快照并依 full/smoke 选取问答，分开保存病例材料和参考答案。 |
| 成功输出 | 图像证据与评测记录。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 非法 subset、无效 smoke 数量或输出已存在时终止。 |
| 转换示例 | subset=smoke → 写出所选放射学图像问答病例 |
| 实现位置 | [`src/ama/importers/vqa_rad.py:90 · import_vqa_rad`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/vqa_rad.py#L90) |
| 源码版本 | `main@8594059` |

#### 症状文本 → 本轮症状证据与参考标签

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_symptom2disease(source, out, *, limit=None, rows=None)` |
| 调用方 | 症状文本数据导入器 |
| 输入 | 症状文本 |
| 转换规则 | 从指定 CSV 记录提取症状叙述及标签，症状写入 turns[].evidence 中 id 为 symptoms 的文本记录，疾病标签写入对应目标的 answer.disease。 |
| 成功输出 | 本轮症状证据与参考标签。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | row 与 limit 同时指定，或行号小于 2 时失败。 |
| 转换示例 | 选择一条 CSV 数据行 → 一个症状文本病例 |
| 实现位置 | [`src/ama/importers/symptom2disease.py:69 · import_symptom2disease`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/symptom2disease.py#L69) |
| 源码版本 | `main@8594059` |

#### 病史、体检、检验与影像报告 → 病例视图

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_mimic_cdm(source, out, *, limit=None, ids=None)` |
| 调用方 | MIMIC-CDM 导入器 |
| 输入 | 病史、体检、检验与影像报告 |
| 转换规则 | 按住院 ID 对齐病史、检查、检验和影像报告，生成配套视图及病例数据。 |
| 成功输出 | 病例视图。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 关键来源表 ID 不一致或病理标签异常时失败。 |
| 转换示例 | 同一住院 ID 的体检和报告 → 归入同一病例资料 |
| 实现位置 | [`src/ama/importers/mimic_cdm.py:153 · import_mimic_cdm`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/mimic_cdm.py#L153) |
| 源码版本 | `main@8594059` |

#### FHIR 或快照 → 患者与病例记录、工具查询资料

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_medagentbench(source, out, *, fhir_base='http://localhost:8080/fhir/', snapshot=None, ids=None, limit=None, timeout=60)` |
| 调用方 | MedAgentBench 导入器 |
| 输入 | FHIR 或快照 |
| 转换规则 | 从本地快照或指定 FHIR 服务抽取患者、观察与任务，写入运行与评分材料。 |
| 成功输出 | 患者与病例记录、工具查询资料。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 已有输出目录、非正 timeout 或非法 limit 时拒绝导入。 |
| 转换示例 | 锁定的快照与一个任务 ID → 可运行病例及本地查询资料 |
| 实现位置 | [`src/ama/importers/medagentbench.py:848 · import_medagentbench`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/medagentbench.py#L848) |
| 源码版本 | `main@8594059` |

#### Parquet 中每题 2–5 个有序图像帧 → 独立 frame 证据

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_medframeqa(source, out)` |
| 调用方 | MedFrameQA 导入器 |
| 输入 | Parquet 中每题 2–5 个有序图像帧 |
| 转换规则 | 按行校验快照与帧数量，保留帧顺序，逐帧生成证据 ID。 |
| 成功输出 | 独立 frame 证据。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 来源身份、文件摘要或帧数量不符时导入失败。 |
| 转换示例 | 同题 3 张帧图 → 一个问题附 3 项有序图像证据 |
| 实现位置 | [`src/ama/importers/medframeqa.py:21 · import_medframeqa`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/e11d5f1158aea56724c175f30d6647dd6ff0460d/src/ama/importers/medframeqa.py#L21) |
| 源码版本 | `feature/medframeqa-onboarding@e11d5f1` |

#### 题干、选项与归档图像 → 文本及逐图证据

| 字段 | 定义 |
|---|---|
| 实现签名 | `import_medxpertqa_mm(source, out, *, source_lock)` |
| 调用方 | MedXpertQA-MM 导入器 |
| 输入 | 题干、选项与归档图像 |
| 转换规则 | 校验图像归档，按题目原始顺序展开图像，另外保存选项与参考答案。 |
| 成功输出 | 文本及逐图证据。转换产物写入输出目录，函数返回导入或准备报告。 |
| 失败行为 | 图像成员缺失、文件名不安全或来源锁不完整时失败。 |
| 转换示例 | 一题引用两张归档图片 → 问题文本加两个图像证据 |
| 实现位置 | [`src/ama/importers/medxpertqa_mm.py:30 · import_medxpertqa_mm`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7a5ce74582d02d4bfc32a25c444b96f4a86f7102/src/ama/importers/medxpertqa_mm.py#L30) |
| 源码版本 | `feature/medxpertqa-mm-onboarding@7a5ce74` |

#### 临床表和序列级特征表 → 对齐后的病例字段

| 字段 | 定义 |
|---|---|
| 实现签名 | `_clinical_rows(path)`<br>`_features(folder)`<br>`align_rows(clinical, baseline)` |
| 调用方 | HCC 病例构建器 |
| 输入 | 临床表和序列级特征表 |
| 转换规则 | 读取临床表、序列特征表，以临床元组精确匹配病例并记录来源摘要。 |
| 成功输出 | 对齐后的病例字段 |
| 失败行为 | 表头不符、患者序列重复或病例匹配不唯一时失败。 |
| 转换示例 | 同一病例的临床行和两个序列记录 → 一份关联结果 |
| 实现位置 | [`src/ama/importers/hcc_source.py:134 · _clinical_rows`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/importers/hcc_source.py#L134)<br>[`src/ama/importers/hcc_source.py:148 · _features`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/importers/hcc_source.py#L148)<br>[`src/ama/importers/hcc_source.py:79 · align_rows`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/importers/hcc_source.py#L79) |
| 源码版本 | `codex/hcc-prognosis-dataset@de41c80` |

#### 临床字段与六序列 MRI 数值特征 → 病例、序列清单、特征输入

| 字段 | 定义 |
|---|---|
| 实现签名 | `build(clinical_path, radiomics_root, out, *, identity_key, split_lock, image_root=None)` |
| 调用方 | HCC 数据集导入器 |
| 输入 | 临床字段与六序列 MRI 数值特征 |
| 转换规则 | 按 split 锁与病例标识构建数值资料；按实际可用性登记各 MRI 序列。 |
| 成功输出 | 病例、序列清单、特征输入 |
| 失败行为 | 源文件摘要漂移或标识密钥长度不足时失败。 |
| 转换示例 | 病例仅有部分序列 → available_sequences 仅列出实际存在者 |
| 实现位置 | [`src/ama/importers/hcc_prognosis.py:103 · build`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/importers/hcc_prognosis.py#L103) |
| 源码版本 | `codex/hcc-prognosis-dataset@de41c80` |

#### 放射组学表与锁定病例 → 研究用 target.json、按条件提供的 cohort.jsonl

| 字段 | 定义 |
|---|---|
| 实现签名 | `stage_radiomics(source, out)`<br>`prepare_case(source, episode_id, out, *, image='ama-scientific-research:swerex-1.4.0', isolation_receipt=None, condition='research', references=None, reference_hashes=None)` |
| 调用方 | HCC 实验准备程序 |
| 输入 | 放射组学表与锁定病例 |
| 转换规则 | 锁定影像组学表，按病例和实验条件生成工作区输入与研究配置。 |
| 成功输出 | 研究用 target.json、按条件提供的 cohort.jsonl |
| 失败行为 | 输出已存在、病例在锁定队列外或来源锁不符时失败。 |
| 转换示例 | 研究条件下准备一个病例 → target.json 与对应研究配置 |
| 实现位置 | [`src/ama/hcc_dataset.py:22 · stage_radiomics`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_dataset.py#L22)<br>[`src/ama/hcc_dataset.py:63 · prepare_case`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/de41c80621be897b44490a2e27d2bb5dce37a7ee/src/ama/hcc_dataset.py#L63) |
| 源码版本 | `codex/hcc-prognosis-dataset@de41c80` |

### 图像分发、模态标签与视觉专家

#### 图像证据 → 直接图像或视觉工具可见的 ID 与路径

| 字段 | 定义 |
|---|---|
| 实现签名 | `render(turn, folder, *, tools=())` |
| 调用方 | 检索分支的实验运行器 |
| 输入 | 图像证据 |
| 转换规则 | 将可见图像 ID 绑定到工具；根据工具配置决定消息内是否附带图像。 |
| 成功输出 | 直接图像或视觉工具可见的 ID 与路径 |
| 失败行为 | 本地材料缺失时读取失败，后续轮次材料不会提前释放。 |
| 转换示例 | 开启影像专家后，当前图像 ID 进入可见目录 |
| 实现位置 | [`src/ama/runner.py:27 · render`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/runner.py#L27) |
| 源码版本 | `fact-info-search-tools@68e17c6` |

#### 已释放 PNG/JPEG 的 ID 列表、问题 → 多图分析文本与证据 ID

| 字段 | 定义 |
|---|---|
| 实现签名 | `ImageAnalyzer.release_images(images)`<br>`ImageAnalyzer.analyze(query, image_ids)` |
| 调用方 | analyze_images 多图工具 |
| 输入 | 已释放 PNG/JPEG 的 ID 列表、问题 |
| 转换规则 | 按已释放 ID 解析文件，将图像与问题提交视觉专家并记录来源。 |
| 成功输出 | 多图分析文本与证据 ID |
| 失败行为 | ID 未释放、重复、文件非 PNG/JPEG 或总量超限时失败。 |
| 转换示例 | 两个已释放的 ID + 一个比较问题 → 一份多图观察 |
| 实现位置 | [`src/ama/image_analysis_tools.py:47 · ImageAnalyzer.release_images`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/image_analysis_tools.py#L47)<br>[`src/ama/image_analysis_tools.py:50 · ImageAnalyzer.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/68e17c635667508914d4becaa7c0d5f6b47523e7/src/ama/image_analysis_tools.py#L50) |
| 源码版本 | `fact-info-search-tools@68e17c6` |

#### 直接投递或工具专读 → 模型消息、图像目录和工具可见图像

| 字段 | 定义 |
|---|---|
| 实现签名 | `delivery_mode(tools, model_sees_images=True)`<br>`render(turn, folder, *, tools=(), model_sees_images=True)` |
| 调用方 | faithful 分支运行器 |
| 输入 | 直接投递或工具专读 |
| 转换规则 | 结合模型直读开关与工具 image_delivery 设置，选择直接投递或只给工具投递。 |
| 成功输出 | 模型消息、图像目录和工具可见图像 |
| 失败行为 | 路径读写与消息构建中的错误由执行层接收；delivery_mode 本身返回模式值。 |
| 转换示例 | 工具声明 tool_only → 主模型获得图像目录 |
| 实现位置 | [`src/ama/runner.py:62 · delivery_mode`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/runner.py#L62)<br>[`src/ama/runner.py:69 · render`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/runner.py#L69) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### 图像 ID、模态与子模态 → 受控文字目录（含 X-ray、CT、MRI、超声、病理、内镜等）

| 字段 | 定义 |
|---|---|
| 实现签名 | `safe_image_metadata(value)`<br>`format_image_catalog(image_ids, metadata=None)` |
| 调用方 | 运行器与 Web 图像目录 |
| 输入 | 图像 ID、模态与子模态 |
| 转换规则 | 只保留受控 modality、sub_modality 值，按证据 ID 格式化目录。 |
| 成功输出 | 受控文字目录（含 X-ray、CT、MRI、超声、病理、内镜等） |
| 失败行为 | 未知标签降为 unknown；无元数据时仅列出 ID。 |
| 转换示例 | {"modality":"MRI"} → modality=MRI，sub_modality=unknown |
| 实现位置 | [`src/ama/image_catalog.py:23 · safe_image_metadata`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_catalog.py#L23)<br>[`src/ama/image_catalog.py:32 · format_image_catalog`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_catalog.py#L32) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### 上传图像／当前会话 ID 与选定直传图 → 可直接观察、工具专读或混合输入

| 字段 | 定义 |
|---|---|
| 实现签名 | `WebApp.prepare_images(payload)`<br>`WebSession.submit(text, prepared, *, direct_image_ids=(), image_metadata=None)` |
| 调用方 | 交互 Web 会话 |
| 输入 | 上传图像／当前会话 ID 与选定直传图 |
| 转换规则 | 校验上传后按会话登记；submit 按选定图像决定直接投递或交由工具。 |
| 成功输出 | 可直接观察、工具专读或混合输入 |
| 失败行为 | 单次上传超过 4 张或合计超过 24 MiB 时拒绝。 |
| 转换示例 | 上传两张并指定一张直传 → mixed 投递 |
| 实现位置 | [`src/ama/web.py:463 · WebApp.prepare_images`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web.py#L463)<br>[`src/ama/web.py:158 · WebSession.submit`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web.py#L158) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### MedThink 病例 → 临床文字、逐张影像

| 字段 | 定义 |
|---|---|
| 实现签名 | `MedThinkDataset.case(case_id)`<br>`MedThinkDataset.image(case_id, index)` |
| 调用方 | MedThink 实验页面 |
| 输入 | MedThink 病例 |
| 转换规则 | 按病例标识读取临床字段，按索引提取和校验单张图片。 |
| 成功输出 | 临床文字、逐张影像 |
| 失败行为 | 图片不存在、不可解码或像素数超限时返回对应错误。 |
| 转换示例 | 选择病例中一个有效图像索引 → 字节、后缀、显示文件名 |
| 实现位置 | [`src/ama/web_medthink.py:152 · MedThinkDataset.case`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web_medthink.py#L152)<br>[`src/ama/web_medthink.py:179 · MedThinkDataset.image`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/web_medthink.py#L179) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### 一个已释放图像 ID、元数据与问题 → 专家观察

| 字段 | 定义 |
|---|---|
| 实现签名 | `ImageAnalyzer.release_images(images)`<br>`ImageAnalyzer.release_metadata(metadata)`<br>`ImageAnalyzer.analyze(query, image_ids)` |
| 调用方 | faithful 分支的视觉工具 |
| 输入 | 一个已释放图像 ID、元数据与问题 |
| 转换规则 | 绑定已释放路径及受控元数据，对一个图像 ID 运行专家分析。 |
| 成功输出 | 专家观察 |
| 失败行为 | 请求多个 ID、ID 未释放或服务返回错误时失败。 |
| 转换示例 | 单个 image-1 与问题 → 可回溯到 image-1 的观察 |
| 实现位置 | [`src/ama/image_analysis_tools.py:69 · ImageAnalyzer.release_images`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L69)<br>[`src/ama/image_analysis_tools.py:72 · ImageAnalyzer.release_metadata`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L72)<br>[`src/ama/image_analysis_tools.py:75 · ImageAnalyzer.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_analysis_tools.py#L75) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### 图像、ID 与元数据 → POST /v1/analyze-image

| 字段 | 定义 |
|---|---|
| 实现签名 | `ImageServiceClient.analyze(query, image_id, path, *, image_metadata=None, require_sii=False)` |
| 调用方 | 图像专家适配器 |
| 输入 | 图像、ID 与元数据 |
| 转换规则 | 将图像与标识发送给服务，并核对结果中的 ID、摘要及观察内容。 |
| 成功输出 | 向 /v1/analyze-image 提交请求后，返回通过校验的服务响应对象。 |
| 失败行为 | 缺少观察、返回其他 ID 或图像摘要不匹配时失败。 |
| 转换示例 | image-1 与文件字节 → 经核对的服务响应对象 |
| 实现位置 | [`src/ama/image_service.py:62 · ImageServiceClient.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/image_service.py#L62) |
| 源码版本 | `research/faithful-agent@13aeb51` |

#### 图像 → 文本描述

| 字段 | 定义 |
|---|---|
| 实现签名 | `SIIImageService.analyze(payload)`<br>`SIIConfidenceScorer.__call__(reasoning)` |
| 调用方 | SII HTTP 服务 |
| 输入 | 图像 |
| 转换规则 | 解码图像，生成描述，再以可用推理文本计算置信度。 |
| 成功输出 | answer 与 analysis 保存描述文本，并返回 image_ids、image_sha256、confidence 和 confidence_details。缺少推理文本时 confidence 为 null。 |
| 失败行为 | 图像载荷无效或不是单图请求时拒绝；评分器拒绝超长推理输入。 |
| 转换示例 | 一个合法单图请求 → 描述、图像 ID 和置信度字段 |
| 实现位置 | [`src/ama/sii_image_service.py:122 · SIIImageService.analyze`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/sii_image_service.py#L122)<br>[`src/ama/sii_image_service.py:81 · SIIConfidenceScorer.__call__`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/13aeb519afeb635618e1fd3ab15c46d38bc9e8af/src/ama/sii_image_service.py#L81) |
| 源码版本 | `research/faithful-agent@13aeb51` |

### 三维 MRI、切片与影像向量

#### 3D NIfTI → RAS 取向、百分位归一化、轴向 RGB 切片及位置记录

| 字段 | 定义 |
|---|---|
| 实现签名 | `prepare(root, entry, count)` |
| 调用方 | Engine.read |
| 输入 | root 为体数据根目录；entry 含相对路径和预期 SHA-256；count 为请求层数。支持三维 .nii 与 .nii.gz。 |
| 转换规则 | 核对文件与 SHA-256，重排至接近 RAS 的标准取向；按全体素第 1/99 百分位截断并量化为 8 位，沿第三轴均匀取 min(count, 层数) 层。 |
| 成功输出 | (images, provenance)。images 为有序 PIL RGB 列表；provenance 含 volume_sha256、original_shape、canonical_shape、indices、positions_ras_mm、normalization_bounds。 |
| 失败行为 | 路径越界、文件超过 256 MiB、非三维、超过 3200 万体素、几何无效或强度范围无效时拒绝。 体素值非有限时同样拒绝。 |
| 转换示例 | 重排后 10 层、count=4 → indices=[0,3,6,9] 与 4 张 RGB 图 |
| 实现位置 | [`examples/medgemma_backend/volume.py:15 · prepare`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/examples/medgemma_backend/volume.py#L15) |
| 源码版本 | `cwb/medgemma-mri-tool@7ba694e` |

#### 病例绑定的序列与问题 → 切片提示、MedGemma 观察及证据 ID

| 字段 | 定义 |
|---|---|
| 实现签名 | `Engine.read(request)`<br>`TransformersBackend.answer(images, request, indices)` |
| 调用方 | read_mri 后端 |
| 输入 | 病例绑定的序列与问题 |
| 转换规则 | 按病例和序列解析清单，将切片与各自索引交替放入模型提示，输出与来源绑定。 |
| 成功输出 | 切片提示、MedGemma 观察及证据 ID |
| 失败行为 | 病例序列未获授权或超出模型上下文时失败。 |
| 转换示例 | 绑定序列 T2、请求 8 层 → 返回 Observation，coverage=sampled_axial_slices_only |
| 实现位置 | [`examples/medgemma_backend/engine.py:14 · Engine.read`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/examples/medgemma_backend/engine.py#L14)<br>[`examples/medgemma_backend/engine.py:37 · TransformersBackend.answer`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/examples/medgemma_backend/engine.py#L37) |
| 源码版本 | `cwb/medgemma-mri-tool@7ba694e` |

#### MRI 文件索引、读取请求、带来源和几何信息的观察

| 字段 | 定义 |
|---|---|
| 实现签名 | `Entry`（数据类型）<br>`ReadRequest`（数据类型）<br>`Observation`（数据类型） |
| 调用方 | MRI 工具适配器与模型后端 |
| 输入 | 清单包含相对路径与 SHA-256；请求包含 case_id、sequence、question、slices；观察载荷包含来源、几何信息、模型标识和 raw_answer |
| 转换规则 | Entry 声明路径和 SHA-256，ReadRequest 绑定病例及序列，Observation 将请求、模型版本、几何信息和观察文本组合。 |
| 成功输出 | Entry、ReadRequest、Observation 三种严格数据对象 |
| 失败行为 | 字段类型、ID 格式或切片数越界会触发 Pydantic 校验错误。 |
| 转换示例 | slices=8 可通过范围校验；slices=33 会被拒绝 |
| 实现位置 | [`src/ama/medgemma_mri/schema.py:15 · Entry`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/src/ama/medgemma_mri/schema.py#L15)<br>[`src/ama/medgemma_mri/schema.py:9 · ReadRequest`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/src/ama/medgemma_mri/schema.py#L9)<br>[`src/ama/medgemma_mri/schema.py:19 · Observation`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/7ba694e7ae3862fb8b279ebbaa04cfe9e06705ec/src/ama/medgemma_mri/schema.py#L19) |
| 源码版本 | `cwb/medgemma-mri-tool@7ba694e` |

#### 二维图像 → 像素批次 → 1152 维 MedSigLIP 检索向量

| 字段 | 定义 |
|---|---|
| 实现签名 | `GPUEncoder.prepare_batch(inputs)`<br>`GPUEncoder.encode_prepared(prepared)`<br>`GPUEncoder.encode_batch(inputs)`<br>`encode_batches(encoder, inputs)` |
| 调用方 | MedHEB 影像编码程序 |
| 输入 | 二维图像 |
| 转换规则 | 将输入规范化为 RGB 张量；按配置填充批次，编码后只保留真实样本向量。 |
| 成功输出 | 像素批次 → 1152 维 MedSigLIP 检索向量 |
| 失败行为 | 输入数超出批量上限、张量形状不符或向量归一化失败时报错。 |
| 转换示例 | 同批 2 张合法图像 → 2 × 1152 向量 |
| 实现位置 | [`examples/medheb_backend/encoder.py:80 · GPUEncoder.prepare_batch`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/encoder.py#L80)<br>[`examples/medheb_backend/encoder.py:93 · GPUEncoder.encode_prepared`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/encoder.py#L93)<br>[`examples/medheb_backend/encoder.py:113 · GPUEncoder.encode_batch`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/encoder.py#L113)<br>[`examples/medheb_backend/encoder.py:117 · encode_batches`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/encoder.py#L117) |
| 源码版本 | `image-search@19f977b` |

#### 3D NIfTI → 最多 16 张 448×448 切片 → 归一化切片向量的均值 → 归一化体向量

| 字段 | 定义 |
|---|---|
| 实现签名 | `render_volume(path, *, max_bytes=512 * 1024 ** 2)`<br>`aggregate(vectors)`<br>`encode_volume(encoder, path)` |
| 调用方 | MedHEB 体数据编码器 |
| 输入 | 3D NIfTI |
| 转换规则 | 沿标准取向第三轴选择最多 16 张非空切片，保持平面纵横比后补边；对单位切片向量取均值并再次归一化。 |
| 成功输出 | 最多 16 张 448×448 切片 → 归一化切片向量的均值 → 归一化体向量 |
| 失败行为 | 只接受显式三维数据；向量非有限、维度错误或均值退化时拒绝。 |
| 转换示例 | 有效切片数为 8 → 聚合 8 个向量，输出一个 1152 维单位体向量 |
| 实现位置 | [`examples/medheb_backend/mri.py:34 · render_volume`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/mri.py#L34)<br>[`examples/medheb_backend/mri.py:96 · aggregate`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/mri.py#L96)<br>[`examples/medheb_backend/mri.py:112 · encode_volume`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/mri.py#L112) |
| 源码版本 | `image-search@19f977b` |

#### 编码器与 MRI 预处理参数 → 体向量协议签名

| 字段 | 定义 |
|---|---|
| 实现签名 | `volume_signature(encoder_signature)` |
| 调用方 | MedHEB 体数据索引程序 |
| 输入 | 编码器与 MRI 预处理参数 |
| 转换规则 | 把编码器 JSON 签名和 MRI 预处理协议序列化为键序稳定的 JSON。 |
| 成功输出 | 体向量协议签名 |
| 失败行为 | 编码器签名无法解析为 JSON 时失败。 |
| 转换示例 | 编码器签名 {} → 含 encoder 与 mri_preprocessing 两项的 JSON |
| 实现位置 | [`examples/medheb_backend/mri.py:27 · volume_signature`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/mri.py#L27) |
| 源码版本 | `image-search@19f977b` |

#### 检索范围与返回参考 → 校验后的来源／证据

| 字段 | 定义 |
|---|---|
| 实现签名 | `_selectors(dataset, modality)`<br>`_validate_response(data, *, top_k, query_path, dataset=None, modality=None)` |
| 调用方 | image_search 客户端 |
| 输入 | 检索范围与返回参考 |
| 转换规则 | 校验数据集、模态范围及远端结果的查询绑定、来源与证据 ID。 支持 xray、ct、mri、pathology、microscopy、dermoscopy、oct、fundus、ultrasound、endoscopy。 |
| 成功输出 | 校验后的来源／证据 |
| 失败行为 | 未知模态、范围与响应不一致或结果字段非法时拒绝。 |
| 转换示例 | modality=mri → 仅接受与该范围匹配的响应 |
| 实现位置 | [`src/ama/image_search_tools.py:128 · _selectors`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/image_search_tools.py#L128)<br>[`src/ama/image_search_tools.py:91 · _validate_response`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/image_search_tools.py#L91) |
| 源码版本 | `image-search@19f977b` |

### 科研文件与定位证据

#### PDF 页 → pypdf 提取的文本及解析器版本

| 字段 | 定义 |
|---|---|
| 实现签名 | `main()` |
| 调用方 | 研究容器中的 PDF 读取流程 |
| 输入 | PDF 页 |
| 转换规则 | 从命令行接收路径与从 1 起算的页号，用 pypdf 提取该页文字，并写 JSON 到标准输出。 |
| 成功输出 | pypdf 提取的文本及解析器版本 |
| 失败行为 | 页号超出文档范围时抛出 ValueError；无文字层可产生空文本。 |
| 转换示例 | 第 1 页有文本 Sample → JSON 的 text 字段为该页提取文本 |
| 实现位置 | [`src/ama/evidence/pdf_input.py:9 · main`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/pdf_input.py#L9) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### 分页面文本或 JSON/JSONL 行和字段 → 可引用的证据片段

| 字段 | 定义 |
|---|---|
| 实现签名 | `ResearchSources.read_pdf(path, page, start=0)`<br>`ResearchSources.read_fields(path, fields)` |
| 调用方 | 研究子 Agent 的读取工具 |
| 输入 | 分页面文本或 JSON/JSONL 行和字段 |
| 转换规则 | PDF 按页和句子偏移选段；JSON 用指针定位，JSONL 额外绑定行号。 |
| 成功输出 | 可引用的证据片段 |
| 失败行为 | 页无文字层返回映射错误；JSONL 行号无效或字段太多时拒绝。 |
| 转换示例 | 第 2 行上的 /id → 一个值及指向该行该字段的证据 |
| 实现位置 | [`src/ama/evidence/research_tools.py:131 · ResearchSources.read_pdf`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/research_tools.py#L131)<br>[`src/ama/evidence/research_tools.py:39 · ResearchSources.read_fields`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/research_tools.py#L39) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### JSON Pointer、文件与图像区域等选择器 → 定位的来源值

| 字段 | 定义 |
|---|---|
| 实现签名 | `json_value(raw, pointer, row=None)`<br>`resolve_source(store, source)` |
| 调用方 | 证据来源解析器 |
| 输入 | JSON Pointer、文件与图像区域等选择器 |
| 转换规则 | 读取指定摘要的材料，按 JSON 指针、引用文本范围或图像区域定位并验证原始内容。 |
| 成功输出 | 定位的来源值 |
| 失败行为 | 返回 selector_mismatch、ambiguous 或 upstream_missing 等状态；非法 JSONL 行号也可直接报错。 |
| 转换示例 | JSON 字节 {"a":1} 与指针 /a → 数值 1 |
| 实现位置 | [`src/ama/evidence/sources.py:36 · json_value`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/sources.py#L36)<br>[`src/ama/evidence/sources.py:132 · resolve_source`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/sources.py#L132) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### 投影字段与行选择器 → 原始材料中的位置

| 字段 | 定义 |
|---|---|
| 实现签名 | `locate_origins(store, entry, pointer, row=None, source_root=None, *, transform=None)` |
| 调用方 | 证据溯源查询 |
| 输入 | 投影字段与行选择器 |
| 转换规则 | 依据已锁定的材料和映射，将投影条目追溯到原始表格的行或列。 |
| 成功输出 | 原始材料中的位置 |
| 失败行为 | 来源不可读、映射损坏或定位不唯一时返回相应状态。 |
| 转换示例 | 有来源映射的队列行加字段指针 → 对应原表位置 |
| 实现位置 | [`src/ama/evidence/origins.py:142 · locate_origins`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/evidence/origins.py#L142) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

#### HCC 病例和队列字段 → 原始表格位置映射

| 字段 | 定义 |
|---|---|
| 实现签名 | `build_origin_maps(source, source_root, target, cohort=None)` |
| 调用方 | HCC 溯源准备流程 |
| 输入 | HCC 病例和队列字段 |
| 转换规则 | 检查版本锁、病例身份和映射唯一性，构造待测病例及队列的字段来源。 |
| 成功输出 | 原始表格位置映射 |
| 失败行为 | 版本锁不一致、病例身份重叠或原记录映射不唯一时失败。 |
| 转换示例 | 准备好的 target 与 cohort → 可用于来源定位的映射 |
| 实现位置 | [`src/ama/hcc_origins.py:36 · build_origin_maps`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/60872b25f9e332ae870ad3141b89e117330d69ce/src/ama/hcc_origins.py#L36) |
| 源码版本 | `feature/multi-agent-grounding@60872b2` |

### 检索索引与评测侧表征

#### 可见影像证据与来源表 → 查询清单、已准备资源与目录核验

| 字段 | 定义 |
|---|---|
| 实现签名 | `inventory(dataset_dir)`<br>`stage(inventory_file, *, raw_root, existing_source, existing_lookup, output)`<br>`audit_catalog(inventory_file, catalog)` |
| 调用方 | MedHEB 检索准备与审计程序 |
| 输入 | 可见影像证据与来源表 |
| 转换规则 | 枚举可见查询图像并绑定 DICOM ID 与文件摘要，准备查询资源，核对图像目录与患者重叠。 |
| 成功输出 | 查询清单、已准备资源与目录核验 |
| 失败行为 | 空查询清单、非单轮病例或来源元数据缺少查询 ID 时失败。 |
| 转换示例 | 单轮病例含一张合法胸片 → 清单记录病例 ID、图像 ID、DICOM ID、SHA-256 |
| 实现位置 | [`src/ama/medheb_preparation.py:50 · inventory`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/medheb_preparation.py#L50)<br>[`src/ama/medheb_preparation.py:80 · stage`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/medheb_preparation.py#L80)<br>[`src/ama/medheb_preparation.py:169 · audit_catalog`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/src/ama/medheb_preparation.py#L169) |
| 源码版本 | `image-search@19f977b` |

#### 评分侧胸片报告文本 → （概念，存在／缺失／不确定）集合

| 字段 | 定义 |
|---|---|
| 实现签名 | `extract_assertions(text)` |
| 调用方 | 胸片报告 v2 评分器 |
| 输入 | 评分侧胸片报告文本 |
| 转换规则 | 规范化文本后在有限子句范围内匹配概念及否定、不确定性修饰。 |
| 成功输出 | （概念，存在／缺失／不确定）集合 |
| 失败行为 | 未匹配的概念不产生断言；空匹配结果为空集合。 |
| 转换示例 | No pneumothorax. → pneumothorax 的 absent 断言 |
| 实现位置 | [`src/ama/cxr_report_v2.py:48 · extract_assertions`](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/c607983770d5811a532c86408e604d23e9c1a333/src/ama/cxr_report_v2.py#L48) |
| 源码版本 | `fix/cxr-scorer-v2@c607983` |

MedFrameQA 接收抽取好的帧，MRI 后端读取 NIfTI。图像目录中的 CT、病理等是模态标签；通用 DICOM 序列、WSI 金字塔、原始音频、视频流的专用读取工具在本次注册清单中均未发现。

## 数据接入与病例选择

### 导入命令

- `ama import vqa-rad` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L23)
- `ama import mimic-cxr` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L24)
- `ama import pathvqa` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L26)
- `ama import slake` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L27)
- `ama import rocov2` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L28)
- `ama import symptom2disease` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L29)
- `ama import mimic-cdm` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L33)
- `ama import medagentbench` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/importers/__init__.py#L34)

### Python

- `load_dataset(folder, with_targets=False)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L156)
- `validate_dataset(folder)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L214)
- `validate_visible_files(dataset, *, check_files=True)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L180)
- `Dataset.select(split=None, episode_id=None)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L134)
- `Dataset.episode(episode_id)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L131)

### 数据类型

- `DatasetInfo` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L97)
- `Episode` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L85)
- `Turn` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L69)
- `Evidence` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L47)
- `TargetRecord` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L109)
- `EvalConfig` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/data.py#L117)

## 模型接入与对话

- `Model.from_config(name, config_path='ama.json', timeout=60)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/model.py#L147)
- `Model.complete(history, tools=None)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/model.py#L162)
- `image(path)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/model.py#L61)
- `ResponsesModel.complete(history, tools=None)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/responses_model.py#L72)
- `Agent(model, system='', tools=None, max_calls=8, on_event=None, stop_after_tool=None, on_response=None, on_model_error=None)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/agent.py#L17)
- `Agent.chat(message)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/agent.py#L44)

## 实验执行与轮次控制

- `ama run` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/cli.py#L83)
- `ama chat` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/cli.py#L83)
- `execute(dataset_dir, model, *, mode='run', episode_ids=None, split=None, runs_root=Path('runs'), instruction_file=None, tools_path=None, max_calls=8, input_fn=None, remote_tools=None, concurrency=1, max_run_seconds=None, recovery=None, resume_runs=(), _dataset=None, output_contract_version=CURRENT_OUTPUT_CONTRACT_VERSION, decision_prompt=None, research_config=None, research_display=None)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/runner.py#L132)
- `run_protocol(dataset, instruction_file=None, version=CURRENT_OUTPUT_CONTRACT_VERSION, decision_prompt=None)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/runner.py#L44)
- `render(turn, folder)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/runner.py#L62)
- `exchange(agent, recorder, message, *, episode_id, turn_id)` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/runner.py#L93)



## 远程工具服务

### HTTP

- `GET /v1/info` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/service.py#L138)
- `POST /v1/sessions` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/service.py#L140)
- `POST /v1/sessions/{id}/evidence` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/service.py#L177)
- `POST /v1/sessions/{id}/calls` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/service.py#L179)
- `DELETE /v1/sessions/{id}` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/service.py#L172)

### CLI

- `ama tools init` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/cli.py#L43)
- `ama tools check` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/cli.py#L43)
- `ama tools serve` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/cli.py#L43)
- `ama tools probe` · [源码](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/8594059a400f7c4487614616352c96ecafb4ff38/src/ama/remote_tools/cli.py#L43)
