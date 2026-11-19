"""各曲线的轨迹统计：agent 走的步数 + 工具调用次数。

口径
----
- 以每题【最终提交的轨迹】（jsonl 的 trajectory 字段）为准：搜索方法的
  rollout 探索是瞬时开销，不计入。
- 步数 = 轨迹中 assistant 消息数（一轮思考/动作 = 一步）。
- 工具调用 = 所有 assistant 步的 tool_calls 条目总数，并按工具名细分。
- plain ×8 多数票没存轨迹，只有每次的 model_calls（= 步数），工具数缺失。

用法：python3 traj_stats.py [--per-case]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, str(HERE.parent / "src"))
from ama.data import load_dataset  # noqa: E402

CURVES = [
    ("plain 基线",       ["plain_diagnosis_20261019T195512.jsonl"]),
    ("plain ×8 多数票",  ["plain_mv8_20261021T000825.jsonl"]),
    ("delta d=1 贪心",   ["consistency_20261019T212155.jsonl", "consistency_20261020T085508.jsonl"]),
    ("delta d=2 前瞻",   ["lookahead_delta_d2_20261020T115303.jsonl", "lookahead_delta_d2_20261020T124240.jsonl"]),
    ("delta d=3 前瞻",   ["lookahead_delta_d3_20261020T141833.jsonl"]),
    ("delta d=4 前瞻",   ["lookahead_delta_d4_20261020T205741.jsonl"]),
    ("sim d=1 贪心",     ["oracle_mv_20261019T214209.jsonl", "oracle_mv_20261020T092004.jsonl"]),
    ("sim d=2 前瞻",     ["lookahead_sim_d2_20261020T131057.jsonl"]),
    ("sim d=3 前瞻",     ["lookahead_sim_d3_20261020T153448.jsonl", "lookahead_sim_d3_20261020T203706.jsonl"]),
    ("sim d=4 前瞻",     ["lookahead_sim_d4_20261020T221318.jsonl"]),
    ("sim d=1 旧oracle", ["oracle_20261018T112447.jsonl"]),
]

TOOLS = ["analyze_images", "pubmed_search", "guideline_search", "paper_fulltext",
         "clinical_trial_search"]


def load_rows(files):
    rows = {}
    for f in files:
        p = RUNS / f
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    rows.setdefault(r["case"], r)
    return rows


def traj_stats(row):
    """从 trajectory 字段数步数与工具调用；返回 (步数, Counter)。"""
    traj = row.get("trajectory") or []
    steps = 0
    tools = Counter()
    for m in traj:
        if m.get("role") != "assistant":
            continue
        steps += 1
        for tc in m.get("tool_calls") or []:
            tools[tc.get("name") or "?"] += 1
    return steps, tools


def main():
    first40 = [ep.id for ep in load_dataset(Path("/root/ama_data/medthinkvqa_test"),
                                            with_targets=True).episodes[:40]]
    f40 = set(first40)

    hdr = (f"{'曲线':<15}{'n':>3} {'步数均':>6} {'范围':>7} {'工具均':>6} {'范围':>7} "
           + "".join(f"{t.replace('_search','').replace('clinical_trial','trial')[:12]:>13}" for t in TOOLS))
    print(hdr)
    print("-" * len(hdr))
    per_case = {}
    for name, files in CURVES:
        rows = {c: r for c, r in load_rows(files).items() if c in f40}
        stat = {}
        tot_tools = Counter()
        for c, r in rows.items():
            if "runs" in r:                      # plain ×8：无轨迹，用 model_calls
                mc = [x.get("model_calls") or 0 for x in r["runs"]]
                stat[c] = (sum(mc) / len(mc) if mc else 0, Counter())
            else:
                stat[c] = traj_stats(r)
                tot_tools.update(stat[c][1])
        n = len(rows)
        steps = [s for s, _ in stat.values()]
        calls = [sum(t.values()) for _, t in stat.values()]
        ms = sum(steps) / n if n else 0
        mc = sum(calls) / n if n else 0
        rng_s = f"{min(steps):.0f}~{max(steps):.0f}" if n else "-"
        rng_c = f"{min(calls)}~{max(calls)}" if n else "-"
        cells = "".join(f"{tot_tools.get(t, 0) / n if n else 0:>13.1f}" for t in TOOLS)
        note = "（步数=8次均值,工具未记录）" if any("runs" in r for r in rows.values()) else ""
        print(f"{name:<15}{n:>3} {ms:>6.1f} {rng_s:>7} {mc:>6.1f} {rng_c:>7} {cells}{note}")
        per_case[name] = {c: (s, sum(t.values())) for c, (s, t) in stat.items()}

    if "--per-case" in sys.argv:
        names = [n for n, _ in CURVES if n != "sim d=1 旧oracle"]
        print("\n逐题（步数/工具调用）：")
        print(f"{'case':<14}" + "".join(f"{n[:12]:>14}" for n in names))
        for c in first40:
            cells = []
            for n in names:
                v = per_case.get(n, {}).get(c)
                cells.append(f"{v[0]:>6.0f}/{v[1]:<7d}" if v else f"{'—':>14}")
            print(f"{c:<14}" + "".join(cells))


if __name__ == "__main__":
    main()
