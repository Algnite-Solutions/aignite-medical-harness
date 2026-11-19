# -*- coding: utf-8 -*-
"""Build a portable, offline HTML/image report from frozen confidence results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import importlib.util
import json
from pathlib import Path
import re
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

METRICS = [
    dict(key="token_geomean", name="诊断 token 概率几何均值", group="Token 概率", level="答案级",
         formula=r"c_i=\exp\!\left(\frac{1}{L_i}\sum_{t=1}^{L_i}\log q_{it}\right)",
         plain="对最终诊断字段中各 token 的生成概率取几何平均。",
         collect="直接读取已保存的输出 logprobs，只选与最终诊断文本跨度重叠的 token；不把思考段或整个回复的 token 混入。显式诊断经解析恢复时，对齐原输出中的原文跨度。",
         caution="衡量诊断措辞在模型中的可预测性。概率条件包含已生成的前文，不能直接解释为诊断正确率。缺失或无法对齐的 logprobs 不补值。"),
    dict(key="token_min", name="诊断 token 最小概率", group="Token 概率", level="答案级",
         formula=r"c_i=\min_{1\leq t\leq L_i}q_{it}",
         plain="取最终诊断 token 中最低的那个生成概率。",
         collect="与几何均值使用同一段已对齐的诊断 token；把最低 logprob 取指数，得到最小概率。",
         caution="对罕见病名、缩写、拼写和分词很敏感。一个罕见词的低概率不等于临床推断缺乏依据。"),
    dict(key="token_entropy_lower_bound_confidence", name="Token 熵代理（top-5）", group="Token 概率", level="答案级",
         formula=r"r_t=\max(0,1-\sum_{v\in T_t}p_t(v)),\quad \widehat H_t=-\sum_{v\in T_t}p_t(v)\log p_t(v)-r_t\log r_t,\quad c_i=e^{-\operatorname{mean}_t\widehat H_t}",
         plain="用诊断 token 位置的 top-5 概率及剩余质量估计熵，再对平均熵取负指数。",
         collect="Tₜ 是接口返回的 top-5 token 集。把未返回词表的总概率质量 rₜ 合并成一个类别；只对有合规 top-k 记录的位置计算。规定 0·log 0 = 0。",
         caution="合并尾部会低估完整词表的熵，因此这是熵下界对应的集中度代理，不是完整熵，也不是医学正确概率。"),
    dict(key="verbal_probability", name="自报正确概率", group="模型自评", level="答案级",
         formula=r"c_i=\operatorname{SelfReport}_{\theta}(y_i\mid x),\qquad c_i\in[0,1]",
         plain="模型对自己的某个既定诊断，直接报告它正确的概率。",
         collect="另发一次自评请求：原始问题、病史、全部原图＋指定诊断；不附加该答案的原推理，也不提供标准诊断。读取 JSON 的 probability_correct。与证据充分度共享这次自评请求。",
         caution="这是自报值，未经校准。不能因写出了 0.9，就把它当成已验证的 90% 正确率。", prompt="self"),
    dict(key="evidence_sufficiency_proxy", name="自报证据充分度", group="模型自评", level="答案级",
         formula=r"c_i=\frac{u_i}{10},\qquad u_i=\operatorname{SelfReportEvidence}_{\theta}(y_i\mid x)\in[0,10]",
         plain="让模型自评现有证据对诊断的支持程度，再将 0–10 分除以 10。",
         collect="沿用上一个指标的同一自评请求，读取 evidence_sufficiency：0 为没有支持，5 为有部分支持但存在重要缺口，10 为特异性支持且无重要未解缺口。",
         caution="这是回答模型自身的证据自评，不是独立专家标注，也不是后来用 cfuse 强模型给 Agent CoT 打的可靠性分数。", prompt="self"),
    dict(key="p_true_balanced", name="标签平衡 P(True)", group="二元概率探测", level="答案级",
         formula=r"c_i=\frac{1}{2}\left[\frac{p_1(A)}{p_1(A)+p_1(B)}+\frac{p_2(B)}{p_2(A)+p_2(B)}\right]",
         plain="对同一诊断做两次正确／错误二选一探测，交换 A/B 含义，再平均正确标签的概率。",
         collect="第 1 次 A=正确、B=错误；第 2 次 B=正确、A=错误。每次只生成一个 token，关闭 thinking；读取首位置 top-20 中 A/B 的概率质量并在两者之间重新归一化。",
         caution="某个标签不在 top-20，或任一方向不可观测时，整个分数记为缺失，不当成 0。它是受提示方式影响的概率探测，仍需校准。", prompt="binary"),
    dict(key="lexical_support_loo", name="词面留一支持度", group="答案间一致性", level="答案级",
         formula=r"c_i=\frac{n_{\rm exact}(y_i)-1}{M-1}=\frac{n_{\rm exact}(y_i)-1}{7}",
         plain="其余 7 个答案中，有多少与当前答案的规范化文字完全相同。",
         collect="诊断字符串先做 NFKC、大小写折叠，再以 [a-z0-9]+ 分词并用空格拼接。n_exact 包含当前答案，所以分子减 1。固定 8 次采样、留一分母 7。",
         caution="临床同义词或缩写可能被分到不同组；8 个答案一致也可能一起答错。失败槽不提供支持，但不会缩小分母。"),
    dict(key="semantic_support_loo", name="语义留一支持度", group="答案间一致性", level="答案级",
         formula=r"c_i=\frac{n_{g(i)}-1}{M-1}=\frac{n_{g(i)}-1}{7}",
         plain="先把临床语义等价的诊断聚类，再统计其余答案对当前诊断的支持比例。",
         collect="由对应回答模型对唯一诊断标签做无标准答案的等价性分组：同义词、英美拼写和明确缩写可合并；不同疾病、病因或不兼容亚型保持分离。g(i) 是当前答案所属组。",
         caution="聚类器也可能犯错；聚类失败时相关语义指标缺失。相同语义组的稳定性不等于诊断正确性。", prompt="cluster"),
    dict(key="embedding_support_loo", name="Embedding 软支持度", group="答案间一致性", level="答案级",
         formula=r"c_i=\frac{1}{7}\sum_{j\ne i}K(\cos(e_i,e_j)),\qquad K(s)=\min\!\left(1,\max\!\left(0,\frac{s-0.8}{0.2}\right)\right)",
         plain="用诊断文本 embedding 的余弦相似度，代替完全相等，计算其余答案的软支持。",
         collect="两个实验均使用 all-MiniLM-L6-v2（384 维、mean pooling）。只编码诊断文本，不包含标准答案；文本最多保留前 900 个字符，接口截断上限 256 token。固定分母为 7。",
         caution="0.8 是这次实现已有的启发式阈值，未经医学数据标定；cos=0.85 对应支持 0.25，cos≤0.8 为 0。通用文本相似度不能保证疾病等价。缺失答案不贡献支持。"),
    dict(key="lexical_entropy_confidence", name="词面分布集中度", group="分布集中度", level="病例级",
         formula=r"p_k=\frac{n_k}{8},\qquad H_{\rm lex}=-\sum_kp_k\log p_k,\qquad C_{\rm lex}=e^{-H_{\rm lex}}",
         plain="按规范化文字分组，计算 8 个答案的词面分布熵，再取 exp(−H)。",
         collect="nₖ 为每种规范化诊断的出现次数；使用自然对数。分布越集中分数越高。8 次完全一致为 1，8 次各不相同为 1/8。",
         caution="这是整组分布的一个值，会给本例各个有效答案同一分数，不能用于本例 8 个答案之间的排序。失败槽作为独立单例事件参与熵。"),
    dict(key="semantic_entropy_confidence", name="语义分布集中度", group="分布集中度", level="病例级",
         formula=r"p_k=\frac{n_{g_k}}{8},\qquad H_{\rm sem}=-\sum_kp_k\log p_k,\qquad C_{\rm sem}=e^{-H_{\rm sem}}",
         plain="用临床语义组的频率计算熵，语义上越集中，exp(−H) 越大。",
         collect="与语义留一支持度使用同一次无标准答案的临床等价聚类；对语义组频率计算自然对数熵。取值范围为 1/8 到 1。",
         caution="集中度不关心哪组是正确答案。它可以在模型稳定答错时很高；病例内为常数，也不能挑选本例的最佳答案。聚类失败时记缺失。", prompt="cluster"),
    dict(key="semantic_modal_mass", name="最大语义组占比", group="分布集中度", level="病例级",
         formula=r"C_{\rm sem\ mode}=\frac{\max_k n_{g_k}}{8}",
         plain="取 8 个答案中，最大的临床语义等价组所占比例。",
         collect="沿用相同语义聚类。比如最大组包含 6 个答案，分数就是 6/8=0.75；只取最大组规模，不看其他组如何分布。",
         caution="与熵的区别是它只关心最大组；这是病例级指标，不是每个答案被支持的程度，也不表示最大组一定正确。", prompt="cluster"),
    dict(key="lexical_modal_mass", name="最大词面组占比", group="分布集中度", level="病例级",
         formula=r"C_{\rm lex\ mode}=\frac{\max_k n_{{\rm exact},k}}{8}",
         plain="取出现次数最多的规范化诊断文字，在 8 个采样槽中的比例。",
         collect="规范化规则与词面留一支持度一致。最大有效诊断出现 5 次则为 5/8；固定分母 8，全无有效诊断时实现返回 0。",
         caution="同义表达会拆组；同样的最大组占比可以对应不同的整体熵。病例内同分，不能用来对 8 个答案排序。"),
]

CSS = r"""
[hidden]{display:none!important}:root{--ink:#172d45;--muted:#64768a;--bg:#f4f6fa;--line:#dfe6ef;--blue:#2866ac;--orange:#d67c35}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:88px}body{margin:0;color:var(--ink);background:var(--bg);font:15px/1.7 -apple-system,BlinkMacSystemFont,'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif}a{color:var(--blue)}aside{position:fixed;inset:0 auto 0 0;width:242px;padding:30px 20px;background:#fff;border-right:1px solid var(--line);overflow:auto}.brand{font-size:11px;letter-spacing:.17em;color:var(--muted);font-weight:700}.nav-title{font-size:19px;font-weight:750;margin:10px 0 22px}nav a{display:block;text-decoration:none;color:#43576d;font-size:12px;padding:8px 10px;margin:2px 0;border-radius:6px}nav a:hover,nav a.active{background:#edf3fb;color:#174e8f}nav small{display:block;font-size:10px;color:#8491a3;margin-bottom:2px}.search{width:100%;border:1px solid var(--line);padding:9px;border-radius:7px;background:#f8fafc;margin-bottom:12px}main{margin-left:242px;max-width:1530px;padding:38px 44px 70px}.eyebrow{color:var(--blue);font-size:11px;font-weight:750;letter-spacing:.14em}h1{font-size:34px;letter-spacing:-.035em;line-height:1.3;margin:12px 0}h2{line-height:1.4;margin:0;font-size:23px}h3{font-size:16px;margin:0 0 8px}.lead{color:var(--muted);max-width:950px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}.card,.panel,.metric{background:#fff;border:1px solid var(--line);border-radius:12px}.card{padding:17px 20px}.card small{display:block;color:var(--muted)}.card strong{font-size:26px;font-variant-numeric:tabular-nums}.card span{display:block;color:var(--muted);font-size:12px}.notice{border-left:3px solid #daa25b;background:#fff6e9;padding:14px 18px;border-radius:5px;font-size:13px;margin:18px 0}.panel{padding:24px;margin:20px 0}.toolbar{position:sticky;top:0;z-index:9;display:flex;justify-content:space-between;gap:14px;align-items:center;padding:13px 16px;margin:24px 0;background:rgba(255,255,255,.97);border:1px solid var(--line);border-radius:9px;box-shadow:0 4px 15px #182e4a08}.segmented{display:flex;gap:4px;background:#edf1f6;padding:4px;border-radius:7px}.segmented button{font:inherit;font-size:12px;border:0;padding:8px 12px;border-radius:5px;background:none;color:#64768a;cursor:pointer}.segmented button.selected{background:white;color:var(--ink);box-shadow:0 1px 4px #1c37521a}.mode-note{font-size:11px;color:var(--muted);max-width:500px}.metric{padding:26px;margin:22px 0;scroll-margin-top:90px}.metric-head{display:flex;gap:14px;align-items:flex-start}.ordinal{font-size:23px;color:#99adc6;font-weight:650;font-variant-numeric:tabular-nums}.code{font:11px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace;color:#6e8095;margin:5px 0}.badges{display:flex;gap:6px;margin:9px 0}.badge{font-size:10px;letter-spacing:.04em;border-radius:4px;padding:3px 7px;background:#edf3fb;color:#35648f}.badge.state{background:#f2edf9;color:#775b96}.plain{font-size:15px;margin:16px 0 10px}.formula{padding:17px 20px;background:#f5f8fd;border-left:3px solid #8fb0d7;border-radius:5px;overflow-x:auto;min-height:76px;display:flex;align-items:center}.formula img{width:auto;max-width:100%;height:auto;max-height:110px}.explain{display:grid;grid-template-columns:1fr 1fr;gap:24px;margin:17px 0 20px}.explain p{font-size:12px;color:#53677e;margin:6px 0}.small{font-size:12px;color:var(--muted)}.figure{margin:18px 0 6px}.figure img{display:block;width:100%;height:auto;border:1px solid #eef1f5;border-radius:5px}.figure figcaption{color:var(--muted);font-size:11px;margin-top:8px}.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:11px;font-variant-numeric:tabular-nums;white-space:nowrap}td,th{text-align:left;border-bottom:1px solid #e7edf4;padding:9px 10px}th{color:#697a8c;background:#f7f9fc;font-weight:600}.model-old{color:var(--blue);font-weight:650}.model-new{color:var(--orange);font-weight:650}details{margin-top:14px;font-size:12px}summary{cursor:pointer;color:#456589}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fb;border:1px solid var(--line);padding:14px;border-radius:6px;color:#53677e;font:11px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace}.notes{display:grid;grid-template-columns:1fr 1fr;gap:18px}.notes p{font-size:12px;color:#53677e}.notation{font-family:Georgia,serif;font-size:16px}.overview img{width:100%;height:auto}.stat-line{font-size:12px;color:var(--muted);margin-top:8px}body[data-view='matched'] [data-view='all'],body[data-view='all'] [data-view='matched']{display:none}footer{font-size:11px;color:#7b8ba0;border-top:1px solid var(--line);padding-top:20px;margin-top:30px}.top-link{display:block;margin-top:15px;font-size:11px;text-decoration:none}.empty{color:#7b8ba0}button:focus-visible,a:focus-visible{outline:3px solid #94b6e5;outline-offset:2px}@media(max-width:1000px){aside{width:195px;padding:22px 12px}main{margin-left:195px;padding:25px 22px}.explain{grid-template-columns:1fr}.toolbar{align-items:flex-start;flex-direction:column}.cards{grid-template-columns:repeat(3,1fr)}}@media(max-width:680px){aside{display:none}main{margin-left:0;padding:22px 14px}h1{font-size:26px}.metric{padding:18px}.cards{grid-template-columns:1fr}.notes{grid-template-columns:1fr}.segmented button{font-size:11px;padding:7px 9px}}@media print{aside,.toolbar,.search{display:none}main{margin:0;max-width:none;padding:0}.metric,.panel{break-inside:avoid;box-shadow:none}body{background:white}.metric{margin:16px 0}a{color:inherit}details:not([open]){display:none}}
"""

JS = r"""
const buttons=[...document.querySelectorAll('[data-set-view]')];
buttons.forEach(button=>button.addEventListener('click',()=>{document.body.dataset.view=button.dataset.setView;buttons.forEach(b=>b.classList.toggle('selected',b===button));document.getElementById('mode-note').textContent=button.dataset.setView==='matched'?'每项取两个模型均有有效测量的相同病例，两个面板病例 ID 一致。':'各自使用全部已有有效病例，样本数量与病例组成不同，避免直接比较强弱。';}));
document.getElementById('metric-search').addEventListener('input',e=>{const query=e.target.value.toLowerCase().trim();document.querySelectorAll('nav a[data-search]').forEach(a=>a.hidden=!a.dataset.search.includes(query));});
const observer=new IntersectionObserver(entries=>entries.forEach(e=>{if(e.isIntersecting){document.querySelectorAll('nav a').forEach(a=>a.classList.toggle('active',a.hash==='#'+e.target.id));}}),{rootMargin:'-10% 0px -75% 0px'});document.querySelectorAll('section.metric').forEach(s=>observer.observe(s));
"""


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def fmt(value, places=3):
    return "—" if value is None else f"{value:.{places}f}"


def confidence_interval(value):
    if not value:
        return "—"
    return f"[{fmt(value.get('low'))}, {fmt(value.get('high'))}]"


def formula_image(destination, formula):
    fig = plt.figure(figsize=(12, 1.0))
    fig.text(0.01, 0.45, "$" + formula + "$", fontsize=17, color="#203c5d", va="center")
    fig.savefig(destination, bbox_inches="tight", pad_inches=0.09, transparent=True)
    plt.close(fig)


def panel_scatter(ax, points, stats, model, color, xlim):
    for complete, marker, alpha, size in [(True, "o", .54, 24), (False, "^", .72, 29)]:
        subset = [p for p in points if p["complete_eight"] == complete]
        if subset:
            ax.scatter([p["confidence"] for p in subset], [p["accuracy"] for p in subset],
                       marker=marker, s=size, color=color, alpha=alpha, linewidths=.35, edgecolors="white", zorder=3)
    if stats.get("slope") is not None:
        band = stats["fit_band"]
        grid = np.array(band["x"])
        ax.fill_between(grid, band["low"], band["high"], color=color, alpha=.12, lw=0)
        ax.plot(grid, stats["intercept"] + stats["slope"] * grid, color=color, lw=1.8)
    ax.set(xlim=xlim, ylim=(-.045, 1.045), xlabel="Case mean confidence / proxy score")
    ax.set_title(f"{model}\nn={len(points)}   Pearson r={fmt(stats['pearson_r'])}   Spearman rho={fmt(stats['spearman_rho'])}", fontsize=10, color=color, pad=10)
    ax.grid(color="#e6ebf2", linewidth=.65)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=8)


def pair_figure(images, metric, mode, old_points, new_points, old_stats, new_stats, snapshot_n):
    xs = [p["confidence"] for p in old_points + new_points]
    lo, hi = min(xs), max(xs)
    pad = max((hi - lo) * .05, .018)
    xlim = (max(0, lo - pad), min(1, hi + pad))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.95), sharex=True, sharey=True)
    panel_scatter(axes[0], old_points, old_stats, "Qwen3.5-9B", "#2866ac", xlim)
    panel_scatter(axes[1], new_points, new_stats, "Qwen3.8-27B", "#d27b34", xlim)
    axes[0].set_ylabel("Case accuracy on valid reference labels", fontsize=9)
    fig.suptitle(metric["english"], fontsize=14, fontweight="semibold", y=.99)
    legend = [Line2D([], [], ls="", marker="o", color="#677b91", label="8 scores + 8 labels"),
              Line2D([], [], ls="", marker="^", color="#677b91", label="Partial observations"),
              Line2D([], [], color="#677b91", label="OLS fit"), Patch(color="#677b91", alpha=.15, label="95% case-bootstrap band")]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .012), ncol=4, frameon=False, fontsize=8)
    scope = "Identical case IDs per metric" if mode == "matched" else "All available cases per model; cohorts differ"
    fig.text(.5, -.018, f"{scope} | Qwen3.8 interim snapshot: {snapshot_n}/720 cases | Generator AND reference judge differ", ha="center", fontsize=8, color="#6b7d90")
    fig.subplots_adjust(left=.065, right=.985, bottom=.18, top=.81, wspace=.10)
    for suffix in ["png", "svg"]:
        fig.savefig(images / f"{metric['key']}_{mode}.{suffix}", dpi=170, bbox_inches="tight")
    plt.close(fig)


def statistics_table(pair):
    rows = []
    for key, name, cls in [("old", "Qwen3.5-9B", "model-old"), ("new", "Qwen3.8-27B", "model-new")]:
        value = pair[key]["stats"]
        rows.append(f'<tr><td class="{cls}">{name}</td><td>{value["n_cases"]}</td><td>{value["complete_eight_cases"]}</td><td>{fmt(value["pearson_r"])}</td><td>{confidence_interval(value.get("pearson_case_bootstrap_95"))}</td><td>{fmt(value["spearman_rho"])}</td><td>{confidence_interval(value.get("spearman_case_bootstrap_95"))}</td><td>{fmt(value["r_squared"])}</td></tr>')
    return '<div class="table-wrap"><table><thead><tr><th>模型</th><th>有效病例</th><th>完整8次病例</th><th>Pearson r</th><th>r 的95%区间</th><th>Spearman ρ</th><th>ρ 的95%区间</th><th>R²</th></tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'


def build(old, new_snapshot, out, audit, plots_module, benchmark_module):
    if out.exists():
        raise ValueError("Refusing to overwrite an existing report directory")
    out.mkdir(parents=True)
    images = out / "images"
    images.mkdir()
    audit.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("frozen_correlations", plots_module)
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)
    old_results = read(old / "results.json")
    new_results = read(new_snapshot / "inputs/results.json")
    assert len(old_results) == 720 and len(new_results) < 720
    assert all(len(r["rows"]) == 8 for r in old_results + new_results)
    old_cached = {r["method"]: r for r in read(old / "analysis/all720/correlations/correlations.json")}
    new_cached = {r["method"]: r for r in read(new_snapshot / "correlations/correlations.json")}
    definitions = {r["key"]: r for r in METRICS}
    assert set(definitions) == set(new_cached) == set(old_cached)
    protected = {str(p): digest(p) for p in [old / "results.json", old / "summary.json", new_snapshot / "inputs/results.json", new_snapshot / "inputs/summary.json", plots_module, benchmark_module]}
    scope = {}
    all_new_ids = sorted(r["case_id"] for r in new_results)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "path", "figure.facecolor": "white", "savefig.facecolor": "white"})

    def stats(points, cached=None):
        basic = C.basic(points)
        if cached and all(basic[k] == cached[k] or (basic[k] is not None and cached[k] is not None and abs(basic[k] - cached[k]) < 1e-12) for k in ["n_cases", "pearson_r", "spearman_rho", "slope", "intercept"]):
            return cached
        return C.analyze(points, bootstraps=5000, permutations=10000)

    for index, meta in enumerate(METRICS, 1):
        key = meta["key"]
        meta["english"] = C.ENGLISH[key]
        old_points, new_points = C.points_for(old_results, key), C.points_for(new_results, key)
        old_by_id, new_by_id = {p["case_id"]: p for p in old_points}, {p["case_id"]: p for p in new_points}
        common = sorted(set(old_by_id) & set(new_by_id))
        matched_old, matched_new = [old_by_id[i] for i in common], [new_by_id[i] for i in common]
        assert [p["case_id"] for p in matched_old] == [p["case_id"] for p in matched_new]
        record = {
            "matched": {"case_ids": common,
                        "old": {"points": matched_old, "stats": stats(matched_old, old_cached[key])},
                        "new": {"points": matched_new, "stats": stats(matched_new, new_cached[key])}},
            "all": {"old": {"points": old_points, "stats": stats(old_points, old_cached[key])},
                    "new": {"points": new_points, "stats": stats(new_points, new_cached[key])}},
        }
        scope[key] = record
        for mode in ["matched", "all"]:
            pair = record[mode]
            pair_figure(images, meta, mode, pair["old"]["points"], pair["new"]["points"], pair["old"]["stats"], pair["new"]["stats"], len(new_results))
        formula_image(images / f"{key}_formula.svg", meta["formula"])
        print(json.dumps({"metric": key, "number": index, "matched_cases": len(common)}), flush=True)

    for mode in ["matched", "all"]:
        fig, axes = plt.subplots(4, 4, figsize=(18, 15.5), layout="constrained")
        for ax, meta in zip(axes.flat, METRICS):
            pair = scope[meta["key"]][mode]
            for model, color in [("old", "#2866ac"), ("new", "#d27b34")]:
                pts, st = pair[model]["points"], pair[model]["stats"]
                for complete, marker in [(True, "o"), (False, "^")]:
                    sample = [p for p in pts if p["complete_eight"] == complete]
                    ax.scatter([p["confidence"] for p in sample], [p["accuracy"] for p in sample], s=11, marker=marker, color=color, alpha=.35)
                if st.get("slope") is not None:
                    grid = np.array(st["fit_band"]["x"])
                    ax.plot(grid, st["intercept"] + st["slope"] * grid, color=color, lw=1.4)
            a, b = pair["old"]["stats"], pair["new"]["stats"]
            ax.set_title(f"{meta['english']}\n9B n={a['n_cases']}, r={fmt(a['pearson_r'])} | 27B n={b['n_cases']}, r={fmt(b['pearson_r'])}", fontsize=8.2)
            ax.set(ylim=(-.04, 1.04), xlabel="Case mean confidence", ylabel="Case accuracy")
            ax.tick_params(labelsize=7)
            ax.xaxis.label.set_size(7); ax.yaxis.label.set_size(7)
            ax.grid(alpha=.15)
            ax.spines[["top", "right"]].set_visible(False)
        for ax in list(axes.flat)[13:]:
            ax.set_visible(False)
        description = "Matched cases per metric" if mode == "matched" else "All available cases; cohorts differ"
        fig.suptitle(f"MedThinkVQA | {description}\nBlue: Qwen3.5-9B; orange: Qwen3.8-27B ({len(new_results)}/720 interim) | Circle: complete; triangle: partial", fontsize=14)
        fig.savefig(images / f"overview_{mode}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Extract exact recorded prompts as code data, without importing inference code.
    source = benchmark_module.read_text()
    import ast
    tree = ast.parse(source)
    prompts = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ["SELF_PROMPT", "CLUSTER_SYSTEM"]:
                    prompts[target.id] = ast.literal_eval(node.value)
    prompt_texts = {
        "self": prompts["SELF_PROMPT"] + "<proposed diagnosis>",
        "cluster": prompts["CLUSTER_SYSTEM"],
        "binary": 'Orientation 1: Return A if the proposed diagnosis is correct and B if incorrect.\nOrientation 2: Return B if the proposed diagnosis is correct and A if incorrect.\nReturn exactly one letter, without explanation. Proposed diagnosis: <diagnosis>\n\nAPI overrides: enable_thinking=false, max_tokens=1, temperature=1, top_p=1, top_k=-1, min_p=0, presence_penalty=0, repetition_penalty=1, top_logprobs=20.',
    }
    nav, sections, overview_rows = [], [], []
    for ordinal, meta in enumerate(METRICS, 1):
        key = meta["key"]
        nav.append(f'<a href="#{key}" data-search="{html.escape((meta["name"]+" "+key+" "+meta["group"]).lower())}"><small>{ordinal:02d} · {meta["group"]}</small>{meta["name"]}</a>')
        prompt = ''
        if meta.get("prompt"):
            prompt = '<details><summary>查看实际测量提示词／探测设置</summary><pre>' + html.escape(prompt_texts[meta["prompt"]]) + '</pre></details>'
        figures = []
        for mode in ["matched", "all"]:
            pair = scope[key][mode]
            caption = "两模型使用相同病例 ID；横纵轴范围一致。" if mode == "matched" else "两模型分别使用全部已有有效病例，病例组成和数量不同。"
            figures.append(f'<div data-view="{mode}"><figure class="figure"><a href="images/{key}_{mode}.png" target="_blank"><img loading="lazy" src="images/{key}_{mode}.png" alt="{html.escape(meta["name"])}：两个模型的散点图"></a><figcaption>{caption} 点击图片查看原图 · <a href="images/{key}_{mode}.svg" target="_blank">SVG 矢量图</a></figcaption></figure>{statistics_table(pair)}</div>')
        common_ids = '、'.join(str(int(x.rsplit('-', 1)[1])) for x in scope[key]['matched']['case_ids'])
        sections.append(f'<section class="metric" id="{key}"><div class="metric-head"><span class="ordinal">{ordinal:02d}</span><div><h2>{meta["name"]}</h2><div class="code">{key}</div><div class="badges"><span class="badge">{meta["group"]}</span><span class="badge {"state" if meta["level"]=="病例级" else ""}">{meta["level"]}</span></div></div></div><p class="plain">{meta["plain"]}</p><div class="formula"><img src="images/{key}_formula.svg" alt="{html.escape(meta["formula"])}"></div><div class="explain"><div><h3>实际计算</h3><p>{meta["collect"]}</p></div><div><h3>分数的含义与边界</h3><p>{meta["caution"]}</p></div></div>{prompt}{"".join(figures)}<details><summary>同病例比较采用的病例编号（{len(scope[key]["matched"]["case_ids"])}例）</summary><p class="small">{common_ids}</p></details><a class="top-link" href="#top">回到顶部 ↑</a></section>')
        for mode in ["matched", "all"]:
            p = scope[key][mode]
            overview_rows.append(f'<tr data-view="{mode}"><td><a href="#{key}">{meta["name"]}</a></td><td>{p["old"]["stats"]["n_cases"]}</td><td>{p["new"]["stats"]["n_cases"]}</td><td class="model-old">{fmt(p["old"]["stats"]["pearson_r"])}</td><td class="model-new">{fmt(p["new"]["stats"]["pearson_r"])}</td><td>{fmt(p["old"]["stats"]["spearman_rho"])}</td><td>{fmt(p["new"]["stats"]["spearman_rho"])}</td></tr>')

    created = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
    overview_images = ''.join(f'<div class="overview" data-view="{mode}"><a href="images/overview_{mode}.png" target="_blank"><img src="images/overview_{mode}.png" alt="13项指标跨模型总览"></a></div>' for mode in ['matched', 'all'])
    old_labels = sum(a.get("correct") in [0, 1] and type(a.get("correct")) is int for r in old_results for a in r["rows"])
    new_labels = sum(a.get("correct") in [0, 1] and type(a.get("correct")) is int for r in new_results for a in r["rows"])
    document = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>MedThinkVQA · 置信度指标与跨模型散点图</title><style>{CSS}</style></head><body data-view="matched"><aside><div class="brand">MEDTHINK / EXPERIMENT NOTE</div><div class="nav-title">置信度指标手册</div><input class="search" id="metric-search" type="search" placeholder="搜索指标 / metric" aria-label="搜索指标"><nav><a href="#top">实验设置与统计口径</a><a href="#overview">13项对比总览</a>{''.join(nav)}</nav><p class="small">离线报告 · 相对路径资源<br>复制整个文件夹即可浏览</p></aside><main><header id="top"><div class="eyebrow">MEDTHINKVQA · CONFIDENCE × CORRECTNESS</div><h1>置信度指标与跨模型散点图</h1><p class="lead">13种 metric 的实际计算方法，以及 Qwen3.5-9B 与 Qwen3.8-27B 在直接多图 VQA 中的表现。每个点代表一个病例，每例计划独立回答8次；当前 Qwen3.8 使用你先前查看的固定 {len(new_results)} 例快照。</p><div class="cards"><div class="card"><small>历史完整实验</small><strong>Qwen3.5-9B</strong><span>720例 × 8次 · {old_labels:,}个有效参考标签</span></div><div class="card"><small>本轮阶段快照</small><strong>Qwen3.8-27B</strong><span>{len(new_results)} / 720例 · {new_labels:,}个有效参考标签</span></div><div class="card"><small>报告范围</small><strong>13 个指标</strong><span>计算公式 · 实际采集方式 · 配对病例图</span></div></div><div class="notice"><strong>比较边界：</strong>两个实验的<strong>生成模型与正确性裁判均不同</strong>：9B实验由9B判分，27B实验由27B判分。相关系数差异是描述性结果，不能单独归因于生成模型。默认视图在每项指标内匹配相同病例；完整样本视图的病例组成不同。</div></header><div class="toolbar"><div class="segmented"><button class="selected" data-set-view="matched">同病例比较 · 默认</button><button data-set-view="all">各自全部已完成</button></div><div class="mode-note" id="mode-note">每项取两个模型均有有效测量的相同病例，两个面板病例 ID 一致。</div></div><section class="panel"><h2>如何读图</h2><div class="notes"><div><h3>横轴：病例平均置信度</h3><p>对该病例某个 metric 的有效答案分数取均值。病例级分布指标本来就是一例一个值。纵轴为该病例<strong>判对次数 ÷ 有效参考裁判次数</strong>，仅在标签齐全时等于判对次数÷8。</p><p><span class="model-old">蓝色：Qwen3.5-9B</span>；<span class="model-new">橙色：Qwen3.8-27B</span>。圆点为8个分数和8个标签都齐全；三角为部分有效观测。图中不加随机抖动，重合点保留原位。</p></div><div><h3>相关与拟合</h3><p>Pearson r 衡量线性关系；Spearman ρ 用平均秩处理同分、衡量单调关系。直线是含截距 OLS，阴影是5000次病例 bootstrap 的95%拟合均值区间，<strong>不是单例预测区间</strong>。不在已观测分数范围外外推。</p><p>保持原始尺度，未按中位数或极值中点切分；也未把缺失补成0。同病例比较只控制病例组成，不共享随机生成，也不代表同一裁判下的因果对照。</p></div></div><details><summary>符号、缺失处理与统一实验设置</summary><p class="small"><span class="notation">M=8</span> 为每例计划答案数；<span class="notation">yᵢ</span> 为第i次诊断；<span class="notation">Lᵢ</span> 为该诊断 token 数；<span class="notation">qᵢₜ</span> 为诊断 token 的条件生成概率；<span class="notation">g(i)</span> 为语义等价组；所有熵用自然对数。</p><p class="small">图表层面，缺失分数和模糊／技术失败的正确性标签都不补0。一致性 metric 的定义内部仍固定8个采样槽：失败答案不提供支持，留一分母仍为7；熵把失败槽当作独立单例事件。语义聚类整体失败则相关语义 metric 缺失。</p><p class="small">直接VLM：问题＋病史＋全部原图；没有Agent循环、没有工具、没有知识卡，标准答案和讨论不进入回答模型。主生成与自评开启Thinking，temperature=1、top_p=0.95、top_k=20、min_p=0、presence_penalty=1.5、repetition_penalty=1、max_tokens=32768。二元P(True)有专门的单token、无Thinking探测设置。旧9B使用解析修复及缺失补判后的结果，未重生成旧VQA。</p><p class="small">本报告是直接VLM的13项置信度实验；不混入cfuse对Agent CoT的0–10可靠性试标，也不混入search深度实验。</p></details></section><section class="panel" id="overview"><h2>13项指标总览</h2><p class="small">先看同病例比较，再逐项检查计算定义与缺失覆盖。相关系数越大，表示样本中正向关系越强；不等同于置信度已校准。</p><div class="table-wrap"><table><thead><tr><th>指标</th><th>9B病例</th><th>27B病例</th><th>9B Pearson</th><th>27B Pearson</th><th>9B Spearman</th><th>27B Spearman</th></tr></thead><tbody>{''.join(overview_rows)}</tbody></table></div>{overview_images}</section>{''.join(sections)}<footer>离线可移植报告 · 图像、公式均在 images/ 内，通过相对路径引用 · 无CDN、外部字体、网络请求或运行时数据加载。<br>构建时间：{created} · 本轮快照固定为{len(new_results)}例；生成实验继续运行，快照不自动刷新。参考标签来自模型裁判，不是独立临床专家真值。<br>实现核对：confidence_metrics.py、medthink_confidence_benchmark.py、repair_vlm_confidence.py；两实验 confidence_metrics.py 的冻结副本哈希一致。</footer></main><script>{JS}</script></body></html>'''
    (out / "index.html").write_text(document, encoding="utf-8")
    assert not any(text in document for text in ["/Users/", "file:///", 'src="http', 'href="http'])
    assert all(digest(Path(p)) == value for p, value in protected.items())
    save(audit / "source_checksums.json", protected)
    save(audit / "statistics_and_points.json", scope)
    save(audit / "metric_definitions.json", METRICS)
    save(audit / "manifest.json", {"created_at": datetime.now(timezone.utc).isoformat(), "old_source": str(old), "new_snapshot": str(new_snapshot), "old_cases": 720, "new_cases": len(new_results), "new_case_ids": all_new_ids, "models": ["Qwen3.5-9B", "Qwen3.8-27B"], "methods": 13, "no_model_calls": True, "missing_imputed": False, "default_view": "same case IDs per metric", "source_files_unchanged": True, "output_directory": str(out), "physical_files_only": True})
    shutil.copy2(__file__, audit / "build_source.py")
    print(json.dumps({"report": str(out / "index.html"), "audit": str(audit), "image_count": len(list(images.iterdir()))}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new-snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--plots-module", type=Path, required=True)
    parser.add_argument("--benchmark-module", type=Path, required=True)
    args = parser.parse_args()
    build(args.old.resolve(), args.new_snapshot.resolve(), args.out.resolve(), args.audit.resolve(), args.plots_module.resolve(), args.benchmark_module.resolve())
