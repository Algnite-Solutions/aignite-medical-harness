"""d 步前瞻（非贪心）搜索：把 consistency / oracle 从「贪心 1 步」升级为「看 d 步再跳 d 步」。

与贪心版的对应关系（关键）
--------------------------
贪心版：每个 step 采 N 个候选；对每个候选执行后再采 N 次算它的 metric（置信度 / 与 gold 相似度）。
        → 每步 rollout 次数 ≈ N 候选 × N 采样。
本脚本：rollout **次数不变**，只是每条 rollout 的**长度从 1 步变成 d 步**。
        再看每个候选**末端（d 步之后）**的 metric，选最优跳过去。

每轮流程
--------
1. 在当前状态采 N 个**外层候选**（N = 每步搜索预算）。
2. 对每个候选 i：执行 → S_i；从 S_i 生成 **N 条 rollout，每条是一条直链走 d 步**
   （每步只采 1 次、执行、继续；**不分叉、不看中间状态**）。
3. 在每条 rollout 的**末端状态**再采 K 次算指标（oracle 用 M 次直接回答）：
   - `delta`（无标签）：末端置信度 = K 次动作文本嵌入的两两余弦均值；
     metric_i = |mean_j(末端置信度) − conf0|，conf0 = 外层 N 个候选的置信度。
   - `sim`（有标签）：末端 = M 次直接回答与标准答案的平均余弦；metric_i = mean_j(末端 sim)。
4. 选 metric 最大的候选，沿它的 rollout **一次前进 d 步**。

终止（老规矩）
------------
本轮所有 rollout 中出现的作答（外层候选本身作答 + 链内某步不再调工具）汇总，
只要 **≥ min_votes(=4) 条作答且严格过半一致** → 取该多数票作答并终止。
另保留 max_steps（按 depth 折算轮数）。

用法
----
    python lookahead_select.py --dataset ../datasets/medthinkvqa_test \
        --models qwen35-t10 qwen35-t10-b --signal delta --depth 2 --n 8 --limit 20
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

import config as C                                          # noqa: E402
import endpoints as EP                                      # noqa: E402
import consistency_select as CS                             # noqa: E402
import oracle_select as O                                   # noqa: E402
from consistency_select import Search, action_text, confidence, diagnosis_of, _norm  # noqa: E402
from plain_diagnosis import _load_dotenv, build_trajectory, semantic_similarity, token_f1  # noqa: E402

from ama.data import load_dataset                           # noqa: E402

CS.embed = O._embed_retry          # 嵌入调用也走重试

DEFAULT_MODEL = C.MODEL
DEFAULT_DATASET = C.DATASET
DEFAULT_TOOLS = C.default("oracle_select", "tools")
SYSTEM = C.default("oracle_select", "system")
N = C.default("oracle_select", "n")
M = C.default("oracle_select", "m")
MIN_VOTES = C.default("oracle_select", "min_votes")
MAX_STEPS = C.default("oracle_select", "max_steps")
OUT_DIR = C.RUNS_DIR


class LookSearch(Search):
    """Search，但 ask 走 oracle_select.ask（含传输重试 + 多端点轮转）。"""
    def ask(self, state=None) -> dict:
        return O.ask(self.temperature, state if state is not None else self.state, tools=self.defs)


def majority(msgs: list[dict], min_votes: int):
    """老规矩：≥min_votes 条作答且严格过半 → 返回 (多数票答案, 票数, 作答数)。"""
    diags = [d for d in (diagnosis_of(x) for x in msgs) if d]
    votes = collections.Counter(_norm(d) for d in diags)
    top = votes.most_common(1)[0] if votes else None
    if len(diags) >= min_votes and top and top[1] * 2 > len(diags):
        first = {_norm(d): d for d in diags}
        return first.get(top[0], top[0]), dict(votes), len(diags)
    return None, dict(votes), len(diags)


def _first_alias() -> str:
    return EP.next_alias("qwen35-t10")


def run_case(case: str, dataset, dataset_dir: Path, tools_path: str, temperature: float | None,
             signal: str, depth: int, n: int, m: int, min_votes: int, max_steps: int,
             eval_k: int | None = None) -> dict:
    eval_k = eval_k or n          # K：末端状态算置信度的采样次数（delta 用）
    search = LookSearch(case, dataset, dataset_dir, _first_alias(), tools_path, temperature)
    tgt = dataset.targets.get(case)
    tt = tgt.turns.get("t1", {}) if tgt else {}
    ref = (tt.get("correct_answer_text") or "").strip() or None

    log: list[dict] = []
    final = None
    stop = "max_steps"
    max_rounds = max(1, max_steps // max(1, depth))

    def one_rollout(st0: list[dict]):
        """从 st0 出发的一条直链：走 depth-1 步；某步不再调工具即提前结束（作答）。"""
        st, ans = st0, None
        for _ in range(2, depth + 1):
            msg = search.ask(st)
            msg.setdefault("role", "assistant")
            if not msg.get("tool_calls"):
                ans = diagnosis_of(msg)
                st = st + [msg]
                break
            st = search.execute(st, msg)
        return st, ans

    def end_metric(st: list[dict]) -> float:
        if signal == "delta":
            return confidence(search.ask_n(st, n=eval_k))
        rep = O.pool_report(O.direct_answers(temperature, st, m), ref)
        return rep["mean_sim"] if rep["mean_sim"] is not None else -1.0

    for rnd in range(1, max_rounds + 1):
        msgs0 = search.ask_n(n=n)
        conf0 = confidence(msgs0) if signal == "delta" else None
        row = {"round": rnd, "candidates": [action_text(x) for x in msgs0],
               "conf0": round(conf0, 4) if conf0 is not None else None,
               "rollouts": None, "chosen": None}
        log.append(row)

        def do(i: int):
            cand = msgs0[i]
            if not cand.get("tool_calls"):
                # 外层候选本身就是作答：吸收态，metric 记最优
                ans = diagnosis_of(cand)
                val = 1.0 if signal == "delta" else (
                    O.score_answers([ans], ref)[0] if ans else -1.0)
                score = abs(val - conf0) if signal == "delta" else val
                return i, search.state + [cand], score, [val], [ans] if ans else [], -1
            st0 = search.execute(search.state, cand)
            with ThreadPoolExecutor(max_workers=n) as ex:
                rolls = list(ex.map(lambda _: one_rollout(st0), range(n)))
            with ThreadPoolExecutor(max_workers=n) as ex:
                vals = list(ex.map(lambda r: end_metric(r[0]), rolls))
            # 逐条链打分，选【末端指标最好】的那条（不再取平均、不再固定第 0 条）
            scores = [abs(v - conf0) for v in vals] if signal == "delta" else list(vals)
            j = max(range(len(scores)), key=lambda k: scores[k])
            ans_all = [a for _st, a in rolls if a]
            return i, rolls[j][0], scores[j], vals, ans_all, j

        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(do, range(n)))

        # 汇总本轮所有作答（外层候选 + 链内终止），按老规矩判多数票
        all_ans = [a for _i, _st, _m, _v, anss, _j in results for a in anss]
        votes = collections.Counter(_norm(a) for a in all_ans)
        top = votes.most_common(1)[0] if votes else None
        row["rollouts"] = [{"i": i, "chain": j, "metric": round(mt, 4)} for i, _, mt, _, _, j in results]
        if all_ans:
            ndiag = len(all_ans)
            first = {_norm(a): a for a in all_ans}
            print(f"  [轮 {rnd}] 外层 {n} 候选  作答 {ndiag}  票数 {dict(votes)}"
                  + (f"  conf0={conf0:.3f}" if conf0 is not None else ""), flush=True)
            if ndiag >= min_votes and top and top[1] * 2 > ndiag:
                final = first.get(top[0], top[0])
                stop = "majority_answer"
                print(f"  ★ 停止：{ndiag} 条作答（≥{min_votes}），多数票 = {final}", flush=True)
                break
        else:
            print(f"  [轮 {rnd}] 外层 {n} 候选  作答 0"
                  + (f"  conf0={conf0:.3f}" if conf0 is not None else ""), flush=True)

        best_i, best_state, best_metric, _, _, best_j = max(results, key=lambda r: r[2])
        row["chosen"] = best_i
        print(f"      各候选最佳链: {[round(mt, 4) for _, _, mt, _, _, _ in results]}\n"
              f"  → 跳 {depth} 步，选候选 #{best_i} 的第 {best_j} 条链"
              f"（末端指标={best_metric:.4f}）", flush=True)
        search.state = best_state

    return {
        "case": case, "stop": stop, "prediction": final, "rounds": len(log),
        "signal": signal, "depth": depth, "system_prompt": SYSTEM, "log": log,
        "trajectory": build_trajectory(search.state), "reference": ref,
    }


def score(row: dict) -> dict:
    pred, ref = row.get("prediction"), row.get("reference")
    row["f1"] = round(token_f1(pred, ref), 4) if pred and ref else 0.0
    try:
        sim = semantic_similarity(pred, ref)
    except Exception as exc:                                    # noqa: BLE001
        sim = None
        row["embed_error"] = f"{type(exc).__name__}: {exc}"
    row["semantic_similarity"] = round(sim, 4) if sim is not None else None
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
    ap = argparse.ArgumentParser(description="d 步前瞻（非贪心）搜索")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    ap.add_argument("--signal", choices=["delta", "sim"], default="delta",
                    help="delta=无标签(置信度变化) / sim=有标签(与标准答案相似度)")
    ap.add_argument("--depth", type=int, default=2, help="每条 rollout 的步长 d（一次跳 d 步）")
    ap.add_argument("--temperature", type=float, default=C.TEMPERATURE)
    ap.add_argument("--tools", default=DEFAULT_TOOLS)
    ap.add_argument("--n", type=int, default=N, help="每步外层候选数（搜索预算）")
    ap.add_argument("--m", type=int, default=M, help="末端 sim 评估采样数（sim 用）")
    ap.add_argument("--eval-k", type=int, default=None,
                    help="末端置信度采样次数 K（delta 用）；默认与 --n 相同")
    ap.add_argument("--min-votes", type=int, default=MIN_VOTES)
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    EP.set_aliases(a.models)
    EP.enable_vision_round_robin(C.VISION_CONFIG)
    O._ALIASES[:] = a.models

    dataset_dir = Path(a.dataset)
    dataset = load_dataset(dataset_dir, with_targets=True)
    cases = a.cases or [ep.id for ep in dataset.episodes[:a.limit]]
    print(f"cases={len(cases)}  models={','.join(a.models)}  signal={a.signal}  depth={a.depth}  "
          f"n={a.n}  m={a.m}  eval_k={a.eval_k or a.n}  min_votes={a.min_votes}  "
          f"max_steps={a.max_steps}  workers={a.workers}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out = OUT_DIR / f"lookahead_{a.signal}_d{a.depth}_{stamp}.jsonl"
    print(f"日志(流式): {out}\n", flush=True)

    order = {c: i for i, c in enumerate(cases)}
    rows: list[dict] = []
    with out.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=a.workers) as ex:
        fut = {ex.submit(run_case, c, dataset, dataset_dir, a.tools, a.temperature,
                         a.signal, a.depth, a.n, a.m, a.min_votes, a.max_steps,
                         a.eval_k): c for c in cases}
        for f in as_completed(fut):
            case = fut[f]
            try:
                row = score(f.result())
            except Exception as exc:                            # noqa: BLE001
                row = {"case": case, "stop": "error", "error": f"{type(exc).__name__}: {exc}",
                       "prediction": None, "reference": None, "f1": 0.0, "semantic_similarity": None}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{len(rows)}/{len(cases)}] {case:<14} 轮={row.get('rounds','?')} "
                  f"stop={row.get('stop')}  F1={row['f1']:.3f}  "
                  f"sim={_fmt(row['semantic_similarity'], '.3f')}  "
                  f"pred={str(row.get('prediction'))[:36]!r}", flush=True)

    rows.sort(key=lambda r: order.get(r["case"], 1 << 30))
    print("\n" + "=" * 78)
    for r in rows:
        print(f"{r['case']:<14} F1={r['f1']:.3f}  sim={_fmt(r['semantic_similarity'], '.3f')}  "
              f"轮={r.get('rounds')}  stop={r.get('stop')}  pred={str(r.get('prediction'))[:36]!r}")
    print("-" * 78)
    print(f"signal={a.signal} depth={a.depth} n={a.n}  n={len(rows)}  "
          f"平均 F1={_fmt(_mean([r['f1'] for r in rows]))}  "
          f"平均语义相似度={_fmt(_mean([r['semantic_similarity'] for r in rows]))}")
    print(f"日志: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())