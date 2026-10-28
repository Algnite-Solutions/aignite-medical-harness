# 预算耗尽、两组均未匹配及 PubMed 返回对比

## 1. 两例预算耗尽：发生了什么，怎么改

当前上限是每例 8 次模型调用，不是 8 次工具调用。一次模型回答可以请求多个工具。
当前循环执行完第 8 次回答中的工具后，直接触发 call_limit，模型没有额外机会读取最后的结果并作答。

- Qwen 病例 29553469：8 轮全部请求工具，围绕胆囊炎与胆绞痛反复检索；其中两次 PubMed 为空，
  一次全文请求没有可用 PMCID，第 8 轮又搜到一条记录，但已没有下一轮生成答案。
- Qwen 病例 23804111：已经拿到憩室炎相关指南和诊断章节，之后反复搜索疾病部位/疼痛位置；
  第 7 和第 8 轮完全相同的查询均返回空列表，没有停止或去重机制。

建议下一轮保持总模型调用数为 8，但只允许前 7 轮取证；第 8 轮不提供工具并明确要求用现有证据提交结论，
允许说明不确定性或弃答，不要求模型强行给出确定诊断。
另可加入同一工具同一参数请求的去重/缓存、空结果后简化查询提示，以及独立的总工具调用预算。
这些策略需要单独记录并与原设置比较，不能把重跑结果覆盖本轮原始结果。
仅提高到 12 或 16 轮可以做预算敏感性检查，但不保证解决重复检索，也会增加成本。

## 2. DeepSeek 的“三例均未匹配”具体是什么

含义：同一个病例的 baseline 和 search 都已提交答案，但现有评分器均未将答案匹配到该病例的标准标签。
不是三次搜索失败，也不是没有返回答案。

| 病例 | 数据集标签 | 无工具答案 | 有工具答案 |
| --- | --- | --- | --- |
| 23128565 | 胰腺炎 | Alcoholic hepatitis（酒精性肝炎） | Severe alcohol-associated hepatitis（重症酒精相关性肝炎） |
| 28678157 | 憩室炎 | Postpolypectomy coagulation syndrome（息肉切除后电凝综合征） | Postpolypectomy coagulation syndrome |
| 25835108 | 憩室炎 | Persistent left upper quadrant intra-abdominal (subdiaphragmatic) abscess（持续性左上腹/膈下腹腔脓肿） | Subdiaphragmatic abscess（膈下脓肿） |

第三例有工具组实际上没有调用工具，直接作答。两组均未匹配仅是自动评分结论；
需要复核病例和任务定义，尤其注意主病、并发症等诊断层级是否一致，不能自动断定模型或标签哪方有临床错误。

## 3. PubMed 返回对比

| 模型 | 非空返回 | 空列表 | 接口错误 | 总调用 |
| --- | --- | --- | --- | --- |
| Qwen | 11 | 6 | 0 | 17 |
| DeepSeek | 24 | 19 | 0 | 43 |
| 合计 | 35 | 25 | 0 | 60 |

所以本轮 PubMed 的“失败”应称为“空结果”：请求完成，但查询没有命中文献。
非空 35 次也不等于 35 次返回内容均对诊断有用。

同一模型、同一病例中的实际例子：

| 模型 | 空结果请求 | 后续或同病例非空请求 | 非空结果 |
| --- | --- | --- | --- |
| Qwen | acute cholecystitis normal white blood cell count postpartum | acute cholecystitis normal WBC leukocytes | 3 篇 |
| DeepSeek | biliary colic acute cholecystitis pain duration vomiting leukocytosis | biliary colic acute cholecystitis diagnosis | 9 篇 |
| DeepSeek | alcoholic hepatitis diagnosis criteria AST ALT ratio bilirubin coagulopathy review | alcoholic hepatitis diagnosis | 5 篇 |
| Qwen | diverticulitis splenic flexure left upper quadrant pain atypical location | diverticulitis splenic flexure left upper quadrant pain | 2 篇 |

这些例子符合“减少限定词可增加命中”的现象，但查询同时改变多个词，不能单凭此确定每个词的因果作用。
本轮非空查询平均 6.57 个按空格分隔的词，空查询平均 8.44 个词；这只是描述性关联，
查询并非独立随机样本，也不是越短越好。

非空返回还存在相关性问题：

- Qwen 的 `diverticulitis splenic flexure left upper quadrant pain` 返回两篇，
  标题分别是盲肠憩室炎的非典型表现和空肠憩室炎穿孔，未直接针对结肠脾曲。
- `acute cholecystitis normal WBC leukocytes` 返回三篇，包含感染性单核细胞增多症相关的无结石性胆囊炎、
  标记白细胞显像，以及东京指南验证研究。它们不能不加区分地作为本例“白细胞正常也可诊断”的证据。
- `biliary colic acute cholecystitis diagnosis` 的结果中有胆囊炎超声诊断综述、胆石病诊断治疗综述，
  从返回标题和摘要看更直接对应模型的鉴别疑问；仍应读取和核对具体内容。

上述判断只基于已保存的返回标题/摘要，未独立重新核验全部原文。
实用改进是同时处理“查不到”和“查到了但偏题”：少量核心概念起步、空结果时简化/换同义词、
非空结果先核对主题与人群再读取全文，并在最终回答中说明资料解决了哪个疑问、仍缺什么证据。

完整逐条对比见 [60 次 PubMed 请求与返回清单](medical-search-pubmed-60-audit.zh-CN.md)。
