# search-depth 实验报告：搜索信号与深度对开放医学诊断的影响

> 2026-10-21 · 数据：`runs/` 下全部 11 条曲线（前 40 题口径）· 复现：`python3 summarize.py`、`python3 traj_stats.py`

## 1. 实验设置

在 MedThinkVQA test（医学影像开放诊断）**前 40 例**上，用 Qwen3.5-9B（双副本轮转）比较不同搜索策略。所有方法共享同一契约：

- 同一 system prompt：隐藏选项，模型自行输出 `Final diagnosis: <病名>`；
- 图像不进 prompt，必须调 `analyze_images` 工具（tool_only）；
- 同一套医疗工具；打分 = token F1 + 句向量语义相似度（对 `correct_answer_text`）。

两个轴：**选择信号**（delta = 无标签置信度变化；sim = 与金标准答案的相似度，**有泄漏，仅作上限对照**）× **搜索深度**（d=1 贪心 / d=2,3,4 前瞻）。另设 plain（无搜索）与 plain×8 多数票（self-consistency）两个基线。

**前瞻搜索**（lookahead）每轮：采 8 候选 → 每候选 8 条直链 rollout 走 d 步 → 只在链末端采 8 次算指标 → 选末端最优的链一次跳 d 步。**终止**：本轮内外层全部作答汇成票池，**≥4 票且最高票严格过半**（分母=作答数，弃权不计）→ 多数票定案。

## 2. 最终结果总表（n=40）

| 曲线 | F1 | sim | 备注 |
|---|---|---|---|
| plain 基线 | 0.1279 | 0.3772 | 无搜索单轨迹 |
| plain ×8 多数票 | 0.0896 | 0.3557 | self-consistency；严格过半仅 5/40 |
| delta d=1 贪心 | 0.0549 | 0.3594 | 无标签 |
| delta d=2 前瞻 | 0.0991 | 0.3680 | 无标签 |
| **delta d=3 前瞻** | 0.1114 | **0.3744** | 无标签峰值 |
| delta d=4 前瞻 | 0.0839 | 0.3051 | 反转，低于 d=1 |
| sim d=1 贪心 | 0.2746 | 0.5838 | 有标签（上限对照） |
| sim d=2 前瞻 | 0.3574 | 0.6264 | 有标签 |
| sim d=3 前瞻 | 0.3709 | 0.6300 | 有标签 |
| **sim d=4 前瞻** | 0.3634 | **0.6363** | 有标签，增益饱和 |
| sim d=1 旧 oracle（τ=0.9 停） | 0.3878 | 0.6523 | n=20，口径不同，历史对照 |

**三句话总结**：
1. **信号质量是第一性的**：有标签（0.63 档）≫ 无标签（0.37 档）≈ plain（0.377）≈ plain×8 投票（0.356）——算力本身不带来收益。
2. **深度收益两边都迅速耗尽**：delta 倒 U（峰 d=3，d=4 反转 0.305）；sim 在 d=2 后饱和（0.626→0.630→0.636）。
3. **self-consistency 基线确认结论**：8 次采样投票在开放诊断空间聚不了票（严格过半仅 5/40 题），增益 ≈0——搜索的价值来自信号，不是重复采样。

## 3. sim 深度曲线 0→3 的逐级机制（F1 视角）

| 阶段 | ΔF1 | 胜/负/平 | 总涨幅 | 总跌幅 |
|---|---|---|---|---|
| d=0→1（plain→贪心） | **+0.147** | 16/1/23 | +6.87 | −1.00 |
| d=1→2（贪心→前瞻2） | **+0.083** | 9/6/25 | +5.30 | −1.98 |
| d=2→3（前瞻2→3） | +0.014 | 9/8/23 | +3.96 | −3.42 |

### 0→1：信号接通，修"无纠偏 + 高方差"（红利最大）

plain 的失败是整题翻车（temp=1.0 单次采样）。贪心 sim 同时修两件事：
- **分支纠偏**：每步评估"执行候选后，从新状态直接作答 8 次与 gold 的相似度"，探测哪个动作会把诊断分布推向 gold；
- **方差压缩**：多数票落在修正后分布的众数上。

典型翻盘：`Intussusception→Crohn's disease(+1.00)`、`Disseminated tuberculosis→HIV-associated nephropathy(+1.00)`、`Metastatic lung cancer→Tuberculosis(+0.50)`。仅跌 1 题。

### 1→2：多看一步，修"短视踩诱饵"（红利次之）

贪心剩下的错是**诱饵答案**（临床常见但不对的直觉诊断）：`Aspergillosis→Nocardiosis(+1.00)`、`Aortic dissection→Aortoesophageal fistula(+1.00)`、`PML→IRIS(+1.00)`。1 步评估下"直接答诱饵"自洽且分高；2 步地平线才能看到"先读片→再鉴别"的链末端收敛到正确答案——**延迟兑现的动作价值只有前瞻估得出**。跌的 6 题是 winner's curse（对 64 条链取 max，单次采样噪声虚高）的开端。

### 2→3：可修的错修完了，只剩 churn（边际归零）

涨幅榜与跌幅榜是**同一批题来回翻烙饼**：`10567 IRIS(+1.0)→PML(−1.0)`、`10550 Paget(+0.6)→IDC(−0.6)`、`10066 卵巢扭转(+0.5)→Chordoma(−0.5)`。剩余错误分三类，深度都不起作用：
1. **坍缩锁案**（15~25% 的题）：第 1 轮投票定案，oracle 从未介入；
2. **金标准本身歧义**：gold 与次优语义同档（10550 的 ref 是 Syringomatous adenoma，答 Paget 也有 0.6 sim），F1 词面匹配形同抛硬币；
3. **模型能力天花板**：从任何状态都组织不出 gold 措辞。

同时 winner's curse 与增益对冲（+3.96 vs −3.42），净 +0.014 是纯随机游走。

## 4. 案例：sim 信号如何一步步把 agent 引向正确答案

> 指标口径：候选是工具调用时，末端 sim = 从该候选的链**末端状态**直接作答 8 次、与 gold 的相似度均值；候选本身是作答（吸收态，链#−1）时，= 该答案与 gold 的相似度。加★为当轮被选中的跳跃。

### 案例 1：mtvqa-10071 —— 三幕剧：读对图 → 识破诱饵 → 全体收敛

> 47 岁女性，CLL + 大剂量激素，发热胸痛咯血，肺内空洞结节。**ref = Nocardiosis**；plain 与贪心 d=1 都答 *Invasive Pulmonary Aspergillosis*（免疫抑制+空洞结节的经典诱饵，sim 0.279，F1=0）；sim d=2 答 **Nocardiosis（sim=1.000，F1=1.0）**。

**轮 1（8 个候选全是"读图"，sim 在挑"读哪张图才改判"）**

```
 候选0 末端sim=0.228  analyze_images: chest/axillary images, masses, cavities…
 候选1 末端sim=0.273  analyze_images: radiographic findings, bone involvement…
 候选2 末端sim=0.277  analyze_images: clinical imaging findings…
 候选3 末端sim=0.252  analyze_images: suspected pathology…
 候选4 末端sim=0.282  analyze_images: chest X-ray/CT, lung fields, mediastinum…
 候选5 末端sim=0.528  analyze_images: medical imaging findings…
★候选6 末端sim=0.584  analyze_images: anatomical region + pathological findings…
 候选7 末端sim=0.289  analyze_images: 47F fever chest pain blood-streaked sputum…
→ 跳 2 步：沿候选6的链（读片 → 整合所见）
```

6/8 个候选的末端 sim 挤在 0.23~0.29——读图"怎么问"差别不大；只有两个组合把模型的作答分布明显拉向 gold（0.53/0.58），信号把这一步押在它们上面。

**轮 2（鉴别诊断浮出水面，诱饵候选被信号直接标低分）**

```
 候选0 末端sim=0.863  pubmed_search: aspergillosis pulmonary nodule cavitation immunocompromised CLL steroid
★候选1 末端sim=1.000  final diagnosis: Nocardiosis            ← 吸收态
 候选2 末端sim=0.303  final diagnosis: Pulmonary aspergillosis ← 诱饵，低分
 候选3 末端sim=0.231  pubmed_search: CLL steroids tuberculosis reactivation…
 候选4 末端sim=0.208  final diagnosis: Disseminated tuberculosis
 候选5 末端sim=0.279  final diagnosis: Invasive pulmonary aspergillosis ← 诱饵，低分
 候选6 末端sim=0.912  analyze_images: masses, lymphadenopathy…
 候选7 末端sim=0.619  pubmed_search: CLL sterile pyuria fever hemoptysis cavitary…
→ 跳 2 步：选 Nocardiosis 吸收态
```

注意候选 0：**查 aspergillosis 的动作拿到 0.86 高分**——sim 评价的不是"你想查什么"，而是"查完之后的状态里你会怎么答"（检索结果把鉴别诊断带向了 nocardia）。而两个直接答 aspergillosis 的候选只有 0.28~0.30，被明确判死。

**轮 3**：8 个候选全部收敛为 `final diagnosis: Nocardiosis`（末端 sim 全 1.0）→ 多数票停止。

**对照：贪心 d=1 怎么走进死胡同**（同一题，steps=6，majority stop，pred=Aspergillosis 0.279）

```
步1 选 analyze_images → 步2 选 analyze_images
步3 选 pubmed_search: CLL steroids invasive pulmonary aspergillosis cavitary…
步4 选 pubmed_search: cavitary lung nodules immunosuppression aspergillosis versus metastasis
步5 选 guideline_search: invasive pulmonary aspergillosis diagnosis…
步6 多数票 = Invasive Pulmonary Aspergillosis ✗
```

每步都选"当下最自洽"的方向 → 越查越确认错误答案（确认偏误被逐步放大）；没有 2 步地平线，它看不到"读片→整合"那条链的末端其实是 nocardia。

### 案例 2：mtvqa-10280 —— 8 选 1 的信号价值

> **ref = Aortoesophageal fistula**；plain 答 *Aortic dissection*（胸痛的另一个经典诱饵）；sim d=2 两轮收工，sim=1.000。

```
轮1  候选0~7 全是 analyze_images 变体，末端 sim：0.544/0.522/0.488/0.563/0.536/★1.000/0.544/0.522
     → 7 个候选挤在 0.49~0.56（读图措辞无关痛痒），唯独候选5的链末端=1.0（读到了瘘的征象）
轮2  8 个候选全部 = final diagnosis: Aortoesophageal fistula（末端 sim 全 1.0）→ 多数票停止
```

这个case把 sim 信号的角色说得很直白：**大多数动作分歧对诊断分布影响甚微，信号的全部价值在于从噪声里认出那一条真正改判的链**。

## 5. 为什么 d=4 不再提升：两种不同机制

### sim（+0.006±0.031，真平）：停止规则封顶 + 名义深度失灵

均值几乎完全被"两类人群构成"还原：

| 曲线 | 坍缩题×均分 | 行走题×均分 | 合成/实测 |
|---|---|---|---|
| sim d=2 | 6×0.383 | 34×0.669 | 0.626 / 0.6264 |
| sim d=3 | 10×0.481 | 30×0.680 | 0.630 / 0.6300 |
| sim d=4 | 5×0.431 | 35×0.666 | 0.636 / 0.6363 |

深度对两类题都够不着：坍缩题第 1 轮锁案（oracle 零介入）；行走题均分 0.669→0.680→0.666 不动——**真实提交深度不随名义 d 增长**（众数永远是 2 轮=1 跳），d=2 的评估地平线对金标准选路已够用。

### delta（−0.069±0.032，胜负 12/19）：无标签信号在长 commit 下真退化

跌幅集中在 34 道行走题（−0.082），且是少数题大崩：`10525: −0.82（3步0.871→8步0.049）`、`10304: −0.54`、`10533: −0.53`。4 步地平线下 |Δ置信度| 混入大量与诊断质量无关的漂移，**一跳 4 步无刹车**，commit 错了回不来。坍缩反而在给 d=4 兜底（6 道简单题 0.48，若被迫深走只会更差）。

## 6. 终止条件与"步数坍缩"

**终止规则**（三脚本同口径）：本轮票池（外层直接作答 + 内层链提前作答混合）≥4 票，且最高票**严格超过票池一半**（分母=作答数，未作答的链弃权不计票）。归一化只合大小写/标点，不合语义变体（hydatid 一族常分裂票型）。

**坍缩**：票池供应量随 depth 膨胀（d=2 每链 1 次作答机会，d=4 有 3 次），停止门槛不变 → 第 1 轮就容易收工：

- **完全坍缩（0 提交步）12.5%~25%**：delta 5~6/40，sim 5~10/40（d=3 最严重 10/40）；
- **半坍缩**：轮数众数=2，绝大多数题实际只提交 1 跳；
- **作用不对称**：delta 的坍缩题（0.48~0.54）显著高于行走题（0.27~0.35）——坍缩在**抬分**；sim 的坍缩题（0.38~0.48）低于行走题（0.67~0.68）——坍缩在**拖后腿**（流行但错误的直觉答案在信号介入前锁案）。
- 机制偏置（吸收态记最优 |1−conf0|）存在但占比小：跳跃中选直接作答候选的比例 delta 4~12%、sim 0~8.5%。

## 7. 轨迹统计（提交轨迹口径，rollout 探索不计）

| 曲线 | 平均步数 | 平均工具调用 | analyze_images | pubmed |
|---|---|---|---|---|
| plain | 8.2 | 11.4 | 7.4 | 3.5 |
| delta 各档 | 2.8~4.1 | 6.1~7.4 | 5.0~6.0 | 0.6~1.2 |
| sim d=1 | 6.8 | 11.1 | 7.7 | 3.0 |
| sim d=2~4 | 2.6~3.6 | 5.2~7.0 | 4.4~5.8 | 0.8~1.1 |

工具结构高度单一：`analyze_images` 占绝对大头，`guideline/paper/trial` ≈0——信息瓶颈在**读图**，检索工具帮不上忙。plain 步数方差大（2~38）是无引导打转（mtvqa-10756 走 38 步仍答错）；搜索的停止规则剪掉了打转，但剪掉打转 ≠ 转向正确。

## 8. 结论与下一步

**结论**：
1. 这个任务上，**信号 ≫ 搜索**。无标签置信度信号在 d=3 到顶（0.3744）仍未追平不搜索的 plain（0.3772）；重复采样投票（0.3557）同样无效——瓶颈是信号质量，不是算力或深度。
2. 当前前瞻实现里**名义深度与真实深度脱钩**（坍缩 + 1 跳众数），深度旋钮已拧不动；delta d=4 的反转是信号真退化，sim 的饱和是停止规则封顶。

**下一步（按优先级）**：
1. `--min-rounds 2`（第 1 轮禁停）：解锁 sim 的坍缩题（0.44 档 → 0.67 档，预估 +0.04~0.06 sim）；delta 预计持平或略降——可检验"坍缩在保护 delta"的判断；
2. 弃权计反对（分母=总链数）或票池与探索解耦：让"还想查"的链有否决权；
3. 评分/归一化层面治"金标准歧义"（语义归一化计票），那是 d≥2 后 F1 churn 的主要来源。
