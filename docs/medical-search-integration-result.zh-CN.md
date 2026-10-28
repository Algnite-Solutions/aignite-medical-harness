# 新版检索工具整合结果

## 工作区与版本

- 分支：`integrate/search-tools-20261028`。
- 工作区：`/Users/cathery/Documents/coding/aignite-medical-harness/runs/search-tool-integration`。
- 已验证的代码提交：`1e3905966fb91192ce78268768962ec4d20b22bc`。
- 两个父提交：原项目基础 `de60bd4` 与 collaborator 新分支 `agent-faithful-reason@ab060a2`。
- 仅本地整合，未推送或创建 PR。后续文档提交不改变上述已验证代码。

原工作区的代码、未提交改动、原始实验和快照都保留；没有覆盖旧结果。
本工作区保留主线已有的 MIMIC-CDM、MedAgentBench、PathVQA 等功能，并合入新版检索及影像委托。

## 已带入的有价值内容

1. 第 8 轮作答收尾：`--reserve-final-call --max-calls 8`，前 7 轮可检索，最后一轮以 `tool_choice="none"` 禁用工具。
   允许提前回答或明确弃答；不会宣称能够保证医学正确或接口永不出错。
2. 整合简短查询建议：约 2–3 个核心概念，保留新版的 PubMed 语法、空结果和全文可用性说明。
3. 保留新版去重补全 PMID/PMCID/DOI 的修复和真实 PubMed 回归测试。
4. 加入实验中观察到的 6 条指南误分类记录，作为公开文献元数据 fixture。
   预印本及明确研究/验证/讨论指南的标题不再因出现 guideline 就被当成正式指南。
   改前 6 条均失败；修复后负例与搜索组合测试通过，已有正式指南回归也通过。
   这仍是保守启发式分类，不是完整的指南权威性认证。
5. 增加 `examples/medical_text_tools.py`，只加载原四个文本检索工具。
   新版 `src/ama/medical_tools.py` 默认还加载影像专家；受控的 MIMIC-CDM 实验使用文本适配入口，避免工具集合变化。
6. 保留双模型实验脚本、逐次请求/响应记录、代码哈希和历史分析文档。
   原始病例数据和日志仍位于原工作区忽略目录，本地链接方便历史报告阅读，未加入 Git。

## 代码验证

- 关键功能组合测试 178 项通过，包括影像委托与最后一轮作答的组合：图像仍只交给专家，引用证据 ID 正常释放，末轮禁止新工具调用。
- 更广离线回归：355 passed，28 skipped。
  当前 Python 环境没有 Pillow/pyarrow，因此未收集 `test_mimic_cxr.py`、`test_pathvqa.py` 两份测试；未为本次任务安装额外依赖。
- 新版 PubMed 真联网回归：10 passed，覆盖已知文章身份、日期/类型检索、两个空结果查询和检索解析信息。
- 提交前 `git diff --cached --check` 通过，无遗留合并冲突。

## 四个关键病例的整合验证

验证模型为 Qwen 和 DeepSeek 官方接口，均只运行 search 组，固定四文本工具，启用末轮作答，最多 8 次模型调用。
验证代码版本为 `1e39059`，配置及完整轨迹位于 `runs/integration-validation/`。
进程读取原工作区 `.env`，本工作区未复制密钥。

| 病例 | 数据集标签 | Qwen 答案 | 调用轮数 | DeepSeek 答案 | 调用轮数 |
| --- | --- | --- | --- | --- | --- |
| 22467312 | 胰腺炎 | 胆囊炎，未匹配 | 3 | 胰腺炎，匹配 | 2 |
| 27062248 | 胰腺炎 | 胆囊炎，未匹配 | 4 | 胆源性胰腺炎，匹配 | 1 |
| 29553469 | 胆囊炎 | 胆囊炎，匹配 | 1 | 结石性胆囊炎，匹配 | 1 |
| 28006070 | 胆囊炎 | 胆囊炎，匹配 | 3 | 胆囊炎，匹配 | 1 |

8/8 正常提交答案，无预算耗尽。Qwen 自动匹配 2/4，DeepSeek 4/4。
所有运行均提前作答，因此本次真模型验证没有触发末轮禁用分支；该分支由模拟与接口载荷测试覆盖。
这是挑选失败病例后的整合回归，只跑了 search，不能视为随机新队列的准确率或新的因果对照。

## 仍未解决的诊断问题

Qwen 在两个胰腺炎病例上这次实际调用了 PubMed，仍答胆囊炎。
22467312 的查询把疼痛、脂肪酶、胆囊壁厚与积液堆在一起而返回空；改写后的结果包含妊娠胰腺炎及儿童胆总管结石个案。
27062248 的搜索主要围绕“胆囊炎中 CT/超声不一致”，没有主动核对胰腺炎的诊断规则。
这说明代码整合和提示改进不能替代证据选择、竞争诊断核对及规则应用。
DeepSeek 的另三例没有调用工具，不能把其 4/4 归因于检索。

因此先前的 32 例整体结论仍保留，本次不把 4 例选择性复测覆盖进历史总分。
下一步如要测固定权威指南是否有效，应另外统一运行无工具、自主检索、固定指南三组。

## 使用入口

```bash
# 在本整合工作区、已加载模型密钥的进程中：
PYTHONPATH=src python -m ama.cli run /path/to/mimic_cdm_open_full_info \
  --model qwen36-dashscope --episode CASE_ID \
  --tools examples/medical_text_tools.py --max-calls 8 --reserve-final-call
```

- [四例验证的机器可读结果](../runs/integration-validation/results.json)
- [代码版本和验证范围](../runs/integration-validation/context.json)
- [保留的历史整体分析](medical-search-error-analysis.zh-CN.md)
