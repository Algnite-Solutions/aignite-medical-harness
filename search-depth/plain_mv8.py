"""plain agent × 8 次独立采样 + 多数投票（self-consistency 基线）。

与搜索曲线的关系
----------------
- 每条轨迹就是 plain_diagnosis 的单次运行：同一 system prompt、同一工具、
  图像 tool_only、温度沿用别名（qwen35-t10 = 1.0，保证 8 次采样有差异）。
- 不做任何搜索/选择信号；只是把「单轨迹」变成「8 轨迹多数票」，
  用来回答：不用搜索，光靠重复采样投票能到多少分？

投票规则
--------
8 条轨迹各出一个 `Final diagnosis`，用 consistency_select._norm 归一化后
按**相对多数**（plurality）计票，第一名即最终预测；同时记录是否拿到
严格过半（>4/8）。轨迹没产出诊断则弃权。

输出
----
runs/plain_mv8_<时间戳>.jsonl，每题一行：
  prediction      多数票诊断（最终预测）
  votes           {归一化诊断: 票数}
  n_answered      8 次中作答次数
  strict_majority 第一名是否 >4 票
  runs            8 次各自的 prediction / f1 / semantic_similarity / tokens
  f1 / semantic_similarity   多数票答案的分数（与其他曲线可比）
  f1_mean / sim_mean         8 次单独打分的均值（≈ plain 基线的期望）

用法
----
    python3 plain_mv8.py --models qwen35-t10 qwen35-t10-b --limit 40 --workers 8
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                              # noqa: E402
import endpoints as EP                          # noqa: E402
from consistency_select import _norm            # noqa: E402
from plain_diagnosis import (                   # noqa: E402
    MAX_CALLS, SYSTEM, _load_dotenv, run_case, score, token_f1, semantic_similarity,
)

from ama.data import load_dataset               # noqa: E402

OUT_DIR = C.RUNS_DIR
DEFAULT_TOOLS = C.default("plain_diagnosis", "tools")


def run_case_mv(case: str, dataset, dataset_dir: Path, tools_path: str,
                temperature: float | None, see_images: bool, k: int, max_calls: int) -> dict:
    """一题跑 k 次独立轨迹，多数票出最终预测。"""
    with ThreadPoolExecutor(max_workers=k) as ex:
        futs = [ex.submit(run_case, case, dataset, dataset_dir, EP.next_alias(C.MODEL),
                          tools_path, temperature, see_images, max_calls)
                for _ in range(k)]
        runs = [score(f.result()) for f in futs]

    preds = [r.get("prediction") for r in runs if r.get("prediction")]
    votes = collections.Counter(_norm(p) for p in preds)
    if votes:
        top_key, top_n = votes.most_common(1)[0]
        first = {_norm(p): p for p in preds}
        final = first[top_key]
    else:
        top_n, final = 0, None

    row = {
        "case": case,
        "stop": "mv",
        "prediction": final,
        "votes": dict(votes),
        "n_answered": len(preds),
        "strict_majority": bool(final and top_n * 2 > k),
        "reference": runs[0].get("reference"),
        "runs": [{"prediction": r.get("prediction"), "f1": r.get("f1"),
                  "semantic_similarity": r.get("semantic_similarity"),
                  "tokens": r.get("tokens"), "model_calls": r.get("model_calls"),
                  "termination": r.get("termination"), "error": r.get("error")}
                 for r in runs],
        "system_prompt": SYSTEM,
    }
    # 多数票答案打分
    ref = row["reference"]
    row["f1"] = round(token_f1(final, ref), 4) if final and ref else 0.0
    try:
        sim = semantic_similarity(final, ref)
    except Exception as exc:                                    # noqa: BLE001
        sim = None
        row["embed_error"] = f"{type(exc).__name__}: {exc}"
    row["semantic_similarity"] = round(sim, 4) if sim is not None else None
    # 8 次单独打分的均值（参考线）
    f1s = [r["f1"] for r in row["runs"] if r.get("f1") is not None]
    sims = [r["semantic_similarity"] for r in row["runs"] if r.get("semantic_similarity") is not None]
    row["f1_mean"] = round(sum(f1s) / len(f1s), 4) if f1s else None
    row["sim_mean"] = round(sum(sims) / len(sims), 4) if sims else None
    return row


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(v, spec=".4f"):
    return "  n/a" if v is None else format(v, spec)


def main() -> int:
    _load_dotenv()
    os.environ.setdefault("AMA_VISION_MODEL", C.VISION_MODEL)
    os.environ.setdefault("AMA_VISION_CONFIG", C.VISION_CONFIG)
    ap = argparse.ArgumentParser(description="plain agent × k 次 + 多数投票")
    ap.add_argument("--dataset", default=C.DATASET)
    ap.add_argument("--models", nargs="+", default=[C.MODEL])
    ap.add_argument("--temperature", type=float, default=C.TEMPERATURE)
    ap.add_argument("--tools", default=DEFAULT_TOOLS)
    ap.add_argument("--k", type=int, default=8, help="每题独立轨迹数")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS)
    a = ap.parse_args()

    EP.set_aliases(a.models)
    EP.enable_vision_round_robin(C.VISION_CONFIG)
    see_images = False                             # 与 plain/搜索曲线同契约：图像走工具

    dataset_dir = Path(a.dataset)
    dataset = load_dataset(dataset_dir, with_targets=True)
    cases = a.cases or [ep.id for ep in dataset.episodes[:a.limit]]
    print(f"cases={len(cases)}  models={','.join(a.models)}  k={a.k}  temp={a.temperature}  "
          f"images=tool_only  workers={a.workers}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out = OUT_DIR / f"plain_mv{a.k}_{stamp}.jsonl"
    print(f"日志(流式): {out}\n", flush=True)

    order = {c: i for i, c in enumerate(cases)}
    rows: list[dict] = []
    with out.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=a.workers) as ex:
        fut = {ex.submit(run_case_mv, c, dataset, dataset_dir, a.tools, a.temperature,
                         see_images, a.k, a.max_calls): c for c in cases}
        for f in as_completed(fut):
            case = fut[f]
            try:
                row = f.result()
            except Exception as exc:                            # noqa: BLE001
                row = {"case": case, "stop": "error", "error": f"{type(exc).__name__}: {exc}",
                       "prediction": None, "reference": None, "f1": 0.0,
                       "semantic_similarity": None}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{len(rows)}/{len(cases)}] {case:<14} 作答={row.get('n_answered','?')}/8  "
                  f"F1={row['f1']:.3f}  sim={_fmt(row['semantic_similarity'], '.3f')}  "
                  f"(单次均值 {_fmt(row.get('sim_mean'), '.3f')})  "
                  f"pred={str(row.get('prediction'))[:36]!r}", flush=True)

    rows.sort(key=lambda r: order.get(r["case"], 1 << 30))
    print("\n" + "=" * 78)
    for r in rows:
        print(f"{r['case']:<14} F1={r['f1']:.3f}  sim={_fmt(r['semantic_similarity'], '.3f')}  "
              f"strict={r.get('strict_majority')}  pred={str(r.get('prediction'))[:36]!r}")
    print("-" * 78)
    n_strict = sum(1 for r in rows if r.get("strict_majority"))
    print(f"k={a.k}  n={len(rows)}  严格过半 {n_strict}/{len(rows)}  "
          f"多数票平均 F1={_fmt(_mean([r['f1'] for r in rows]))}  "
          f"多数票平均 sim={_fmt(_mean([r['semantic_similarity'] for r in rows]))}  "
          f"单次均值 sim={_fmt(_mean([r.get('sim_mean') for r in rows]))}")
    print(f"日志: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
