# 病例 24401869：每轮请求、返回和诊断价值

本次 8 例实验只有这个病例实际调用了搜索工具。以下按原始日志审查全部 7 次调用。
“有价值”指返回文本能回答本例的具体诊断问题，不等于已经证明工具提高诊断准确率。
这是对保存日志的初步证据审查，未独立核验全部原文或进行临床专家复核。

## 病例提供的信息

模型开始检索前已获得完整病例资料：右上腹疼痛、压痛，白细胞 5.3（给定参考范围 4–11），
ALT 402、AST 249，超声报告有胆囊壁水肿、胆结石和轻度扩张。
病史否认在家发热或寒战，本次提供的化验列表没有 CRP。
原始超声中的征象名称为 `positive sonographic ___ sign`，已经脱敏；“Murphy sign”是模型补出的名称，不能视为原报告明确记载。

## 第 1 次：guideline_search

原始请求：

```json
{"query":"acute cholecystitis diagnosis criteria","max_results":3}
```

即：找急性胆囊炎诊断标准，最多 3 条。

实际返回 3 条在线 Europe PMC 记录，均包含标题、年份、标识符及前 800 字符摘要：

| 返回记录 | 对本例的诊断价值 |
| --- | --- |
| 2021，PMID 32954466：比较符合与不符合东京指南标准患者的经皮胆囊引流结局 | 研究对象与疾病相关，但它是研究指南应用的论文，不是指南本身。工具仅因标题出现 guidelines 就误标为临床实践指南。 |
| 2013，PMID 23340953：TG13 急性胆囊炎诊断标准和严重程度分级 | 直接相关，可帮助定位诊断标准；摘要被截断，不能代替完整标准。 |
| 2012，PMID 22872303、PMCID PMC3429769：修订东京指南中的新诊断标准 | 直接相关，并提供下一步能读全文的 PMCID。 |

判断：**有定位资料的价值，但结果混入误分类记录，且没有确认是最新指南。**

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-1.json)

## 第 2 次：paper_fulltext

原始请求：

```json
{"pmcid":"PMC3429769","section":"diagnostic criteria","max_chars":10000}
```

即：读取上一步第三篇文章中与诊断标准有关的章节，总文本上限 10000 字符。

实际返回：

- Sec4：旧版 TG07 标准的验证结果，未截断。
- Sec5：TG13 标准的修订说明和诊断标准表，未截断。
- Sec6：TG13 标准的验证结果，被截断。

Sec5 给出了可用于核对病例的明确规则：

- A：局部表现，例如右上腹疼痛、压痛。
- B：全身炎症，例如发热、CRP 升高、白细胞升高。
- C：特征性影像表现。
- 疑似诊断需要 A+B，确定诊断需要 A+B+C。

判断：**这是本次最有诊断价值的返回。** 它能帮助模型检查病例证据是否满足规则。
本例 A 有明确对应证据，C 有支持性发现；模型没有交代 B 的支持证据。
价值在于帮助识别证据缺口，不能只把指南作为最终结论的背书。

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-2.json)

## 第 3 次：pubmed_search

原始请求：

```json
{"query":"acute cholecystitis vs acute hepatitis laboratory differentiation ALT AST bilirubin","retmax":3,"abstract":true}
```

即：找胆囊炎与肝炎在 ALT、AST、胆红素等方面的鉴别依据。

实际返回：`[]`。

判断：**本轮没有新增诊断证据。** 空结果不代表已经排除肝炎，也不代表不存在相关研究。

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-3.json)

## 第 4 次：pubmed_search

原始请求：

```json
{"query":"acute cholecystitis elevated transaminases ALT AST","retmax":3,"abstract":true}
```

即：找胆囊炎与肝酶升高的关系。

实际返回 3 篇论文的元数据和完整摘要，没有读取全文：

| 返回记录 | 对本例的诊断价值 |
| --- | --- |
| 2014，PMID 24518492：没有胆总管结石但肝酶升高的急性胆囊炎患者特征 | 直接回答一部分疑问：肝酶升高与胆囊炎并非互斥。但不能据此确认本例肝酶升高的原因或幅度。 |
| 2023，PMID 37525805：影像或化验不典型的急性胆囊炎个案 | 提醒模型存在非典型表现，但单例不能证明本例诊断。 |
| 2023，PMID 38249273：妊娠期胆源性胰腺炎个案 | 本轮用于解释胆囊炎肝酶升高时，直接帮助较小。 |

判断：**部分有价值，以第一篇最直接相关。** 但没有补上诊断标准 B 项的证据。

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-4.json)

## 第 5 次：pubmed_search

原始请求：

```json
{"query":"acute cholecystitis markedly elevated ALT AST >200 without choledocholithiasis","retmax":3,"abstract":true}
```

即：进一步查没有胆总管结石时，胆囊炎能否伴随 ALT、AST 超过 200 的明显升高。

实际返回：`[]`。

判断：**本轮没有新增诊断证据。** 没有找到模型希望获得的、更贴合本例数值的资料。

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-5.json)

## 第 6 次：pubmed_search

原始请求：

```json
{"query":"acute cholecystitis transaminitis mechanism","retmax":3,"abstract":true}
```

即：找胆囊炎导致肝酶升高的机制。

实际返回 1 篇完整摘要：2026，PMID 42441034，汉坦病毒感染中的胃肠道、肝胆和胰腺表现综述。

判断：**本轮诊断价值低，结果偏题。** 摘要提到肝酶升高和胆囊炎，但主题是汉坦病毒感染，
没有直接回答本例胆囊炎相关肝酶升高的机制，也不能借此引入汉坦病毒诊断。

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-6.json)

## 第 7 次：pubmed_search

原始请求：

```json
{"query":"acute cholecystitis sonographic Murphy sign gallbladder wall edema diagnosis","retmax":3,"abstract":true}
```

即：找超声 Murphy 征、胆囊壁水肿与胆囊炎诊断的关系。

实际返回 3 篇完整摘要：

| 返回记录 | 对本例的诊断价值 |
| --- | --- |
| 1995，PMID 7730462：超声 Murphy 征的诊断价值 | 有价值，尤其是摘要指出假阳性及单独使用的局限；不是单向支持“阳性就确诊”。 |
| 2019，PMID 31000429：床旁超声发现出血性胆囊炎个案 | 与影像相关，但属于特殊个案，对当前病例的直接帮助有限。 |
| 1989，PMID 2673314：胰腺炎中的胆囊超声表现 | 有鉴别和限制过度解读的价值：返回摘要说明部分胆囊超声异常也会出现在胰腺炎中。 |

判断：**有辅助判断影像证据的价值，尤其能提醒这些表现并非绝对特异。**
但本例原始征象名称被脱敏，模型不能把完整的 Murphy 征阳性当成确定输入。

[本轮完整请求和返回](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-7.json)

## 对工具价值的结论

| 工具 | 这次实际观察到的价值 | 不能据此声称什么 |
| --- | --- | --- |
| guideline_search | 能定位相关诊断标准文章，但混入了误分类记录 | 不能声称返回结果全是正确或最新指南 |
| paper_fulltext | 成功提供完整关键标准 Sec5，能核对病例证据缺口 | 不能声称模型已经正确应用标准 |
| pubmed_search | 部分结果解释肝酶表现、提示影像局限；另有空结果和偏题结果 | 不能把搜到文献等同于确诊依据 |
| clinical_trial_search | 本病例未调用；另一次明确调用检查只证明能连通并返回记录 | 没有证据证明它对本轮病例诊断有帮助 |

有工具和无工具两组对本病例均回答急性胆囊炎，均匹配数据集标签。
因此，目前可以说部分检索信息具有诊断相关价值，但不能说已经证明工具提高了诊断准确率。
最明显的问题是模型读到了标准，却没有明确核对 B 项，就声称满足完整标准。


## 第 3、5 轮空结果的进一步核查

2026-10-28 重放这两条查询，直接查看 PubMed ESearch 的 count、querytranslation 和 warninglist。
这是后续重放结果；原始病例运行没有保留 ESearch 的这些底层字段。

- 第 3 轮：仍返回 count=0。PubMed 把词组大多用 AND 连接，连 vs 也是必需词；
  differentiation 还扩展到了 cell differentiation。模型写了较长的自然语言式关键词串，
  数据库实际执行的是更苛刻且含偏离语义扩展的匹配条件。
- 第 5 轮：仍返回 count=0。without 被明确列入 phrasesignored（被忽略），
  >200 没有成为化验数值大于 200 的筛选，而是变成普通检索词 200；
  查询仍要求匹配 choledocholithiasis，不能理解成排除了胆总管结石。

因此，这两次空结果更应归因于当前检索表达的限制和语义偏差，不能推断医学上不存在相关文献。
两次都调用 pubmed_search；这个工具目前直接转发查询，没有改写自然语言或向模型暴露查询解析警告。

原始底层重放结果：

- [第 3 轮解析](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-3-esearch-replay.json)
- [第 5 轮解析](../runs/medical-search-pilot-qwen36-dashscope/retrieval-audit/call-5-esearch-replay.json)
