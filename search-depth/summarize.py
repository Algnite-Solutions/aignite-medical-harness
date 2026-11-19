"""汇总 search-depth 所有曲线的结果（按曲线合并多个 jsonl、按 case 去重）。

口径：HANDOVER §4 的文件对应关系；plain 是 100 题全集，只取数据集前 40 题。
用法：python3 summarize.py            # 汇总表
      python3 summarize.py --per-case # 追加逐题 sim 矩阵
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
sys.path.insert(0, str(HERE.parent / "src"))
from ama.data import load_dataset  # noqa: E402

# 曲线名 → (数据文件列表, 说明)
CURVES = [
    ("plain 基线",        ["plain_diagnosis_20261019T195512.jsonl"], "无搜索单轨迹"),
    ("plain ×8 多数票",   ["plain_mv8_20261021T000825.jsonl"], "self-consistency"),
    ("delta d=1 贪心",    ["consistency_20261019T212155.jsonl", "consistency_20261020T085508.jsonl"], ""),
    ("delta d=2 前瞻",    ["lookahead_delta_d2_20261020T115303.jsonl", "lookahead_delta_d2_20261020T124240.jsonl"], ""),
    ("delta d=3 前瞻",    ["lookahead_delta_d3_20261020T141833.jsonl"], ""),
    ("delta d=4 前瞻",    ["lookahead_delta_d4_20261020T205741.jsonl"], ""),
    ("sim d=1 贪心",      ["oracle_mv_20261019T214209.jsonl", "oracle_mv_20261020T092004.jsonl"], "有标签"),
    ("sim d=2 前瞻",      ["lookahead_sim_d2_20261020T131057.jsonl"], "有标签"),
    ("sim d=3 前瞻",      ["lookahead_sim_d3_20261020T153448.jsonl", "lookahead_sim_d3_20261020T203706.jsonl"], "有标签"),
    ("sim d=4 前瞻",      ["lookahead_sim_d4_20261020T221318.jsonl"], "有标签"),
    ("sim d=1 旧oracle",  ["oracle_20261018T112447.jsonl"], "τ=0.9 停，n=20"),
]


def load_rows(files: list[str]) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for f in files:
        p = RUNS / f
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                rows.setdefault(r["case"], r)   # 先写先赢（同 case 多文件时取较早的）
    return rows


def mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def main() -> None:
    first40 = [ep.id for ep in load_dataset(
        Path("/root/ama_data/medthinkvqa_test"), with_targets=True).episodes[:40]]
    f40 = set(first40)

    print(f"{'曲线':<16}{'n':>4} {'F1':>8} {'sim':>8}  {'停止分布':<22}备注")
    print("-" * 78)
    per_case: dict[str, dict[str, float]] = {}
    for name, files, note in CURVES:
        rows = {c: r for c, r in load_rows(files).items() if c in f40}
        f1 = mean([r.get("f1") for r in rows.values()])
        sim = mean([r.get("semantic_similarity") for r in rows.values()])
        stops: dict[str, int] = {}
        for r in rows.values():
            stops[r.get("stop", "?")] = stops.get(r.get("stop", "?"), 0) + 1
        stop_s = ",".join(f"{k}:{v}" for k, v in sorted(stops.items()))
        f1s = f"{f1:.4f}" if f1 is not None else " n/a "
        sims = f"{sim:.4f}" if sim is not None else " n/a "
        print(f"{name:<16}{len(rows):>4} {f1s:>8} {sims:>8}  {stop_s:<22}{note}")
        per_case[name] = {c: r.get("semantic_similarity") for c, r in rows.items()}

    if "--per-case" in sys.argv:
        names = [n for n, _, _ in CURVES if n != "sim d=1 旧oracle"]
        print("\n逐题 semantic_similarity：")
        print(f"{'case':<14}" + "".join(f"{n[:12]:>14}" for n in names))
        for c in first40:
            cells = []
            for n in names:
                v = per_case.get(n, {}).get(c)
                cells.append(f"{v:>14.3f}" if v is not None else f"{'—':>14}")
            print(f"{c:<14}" + "".join(cells))


if __name__ == "__main__":
    main()
