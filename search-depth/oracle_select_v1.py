"""Oracle 引导搜索（选择信号 = 与标准答案的嵌入相似度）。

!! 警告：结果含测试集泄漏，不可作为方法性能与 plain/consistency 公平对比 !!
-----------------------------------------------------------------------------
本脚本在选择候选方向时，直接把「模型直接回答」与 targets.jsonl 的 correct_answer_text
算嵌入余弦相似度作为打分——即用到了标准答案。因此它的正当用途只有：
  1) 搜索上限（ceiling）分析：完美选择信号下搜索能到什么水平，
     反推 consistency_select 等无监督信号还有多大改进空间；
  2) 训练数据 / 轨迹筛选：用 oracle 挑出能走到正确答案的轨迹。
任何把本脚本分数当作"方法性能"与无 oracle 基线并列比较的做法都是无效的。

与 consistency_select.py 的关系
------------------------------
题面/契约完全对齐（同 config.SYSTEM_DIAGNOSIS、隐藏 options、tool_only 图像、
同 medical_tools、同 token F1 + 语义相似度打分）。差别在每步的评估与选择：

1. 当前状态先让模型直接回答 M 次（不带工具 + 提交式提示），
   每个答案与标准答案算嵌入余弦 → pool；最佳 sim ≥ τ_stop 即停止并取该答案
2. 否则采样 N 个动作候选；作答候选只做阈值命中检查与票数记录，不参与方向选择
   （当前状态的 pool 已覆盖"立即作答"选项，无需再把作答当动作前进）
3. 工具候选执行后，新状态再直接回答 M 次，score = 这 M 个答案对标准答案的平均 sim
4. 选 score 最大者前进（不是 |Δ|，是「回答正确答案概率最大」的方向）
5. 停止：oracle_hit（命中阈值）/ no_tool_candidates / max_steps
   到 max_steps 时取当前 pool 最佳答案为作答；全程最佳答案另记为 best_ever（更松的上限）

记录：runs/oracle_<时间戳>.jsonl，一行一个 case，含每步 pool/候选 score/选择。

用法
----
    python oracle_select.py --limit 20
    python oracle_select.py --cases mtvqa-10341 --n 4 --m 4 --max-steps 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time as _time
import urllib.error as _uerr
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                                          # noqa: E402
from plain_diagnosis import (                               # noqa: E402
    _load_dotenv, build_trajectory, cosine, embed, extract_diagnosis,
    semantic_similarity, token_f1,
)
from consistency_select import Search, action_text, diagnosis_of  # noqa: E402

from ama.data import load_dataset                           # noqa: E402
from ama.model import Model, ModelError                     # noqa: E402

# ---------------------------------------------------------------- 默认设置（统一来自 config.py）
DEFAULT_MODEL = C.MODEL
DEFAULT_DATASET = C.DATASET
DEFAULT_TOOLS = C.default("oracle_select", "tools")
SYSTEM = C.default("oracle_select", "system")
N = C.default("oracle_select", "n")
M = C.default("oracle_select", "m")
MAX_STEPS = C.default("oracle_select", "max_steps")
TAU_STOP = C.default("oracle_select", "tau_stop")
OUT_DIR = C.RUNS_DIR

# 提交式直接回答的提示（仅用于评估采样，不进最终状态）
DIRECT_NUDGE = (
    "Based on the case and everything gathered so far, commit to your single most likely "
    "diagnosis now. Reply with exactly one line in the form 'Final diagnosis: <short disease "
    "or syndrome name>'. Do not call any tool, do not explain."
)


# ---------------------------------------------------------------- 传输层重试（方法无关）
def _retryable(fn):
    """ModelError(连接/5xx/429) 与 urllib 传输错误做最多 4 次退避重试；确定性 4xx 不重试。"""
    def wrapped(*a, **kw):
        for attempt in range(4):
            try:
                return fn(*a, **kw)
            except ModelError as exc:
                status = getattr(exc, "http_status", None)
                if attempt == 3 or (status is not None and status < 500 and status != 429):
                    raise
                _time.sleep(5 * (attempt + 1))
            except (_uerr.HTTPError, _uerr.URLError, TimeoutError, OSError):
                if attempt == 3:
                    raise
                _time.sleep(5 * (attempt + 1))
    return wrapped


_complete_retry = _retryable(Model.complete)
_embed_retry = _retryable(embed)


# ---------------------------------------------------------------- 直接回答采样与 oracle 打分
def ask(model_alias: str, temperature: float | None, state: list[dict],
        tools: list[dict] | None = None) -> dict:
    m = C.apply_temperature(Model.from_config(model_alias, C.CONFIG_PATH, timeout=600), temperature)
    reply = _complete_retry(m, state, tools=tools)
    reply.setdefault("role", "assistant")
    return reply


def direct_answers(model_alias: str, temperature: float | None, state: list[dict],
                   m: int = M) -> list[str | None]:
    """在当前状态直接回答 m 次：不带工具 + 提交式提示。返回抽取出的诊断名（可为 None）。"""
    eval_state = state + [{"role": "user", "content": DIRECT_NUDGE}]
    with ThreadPoolExecutor(max_workers=m) as ex:
        msgs = list(ex.map(lambda _: ask(model_alias, temperature, eval_state, tools=None),
                           range(m)))
    return [extract_diagnosis(msg.get("content") or "") for msg in msgs]


def score_answers(answers: list[str | None], ref: str) -> list[float]:
    """每个答案与标准答案的嵌入余弦；取不出答案的记 -1（最差）。批量一次嵌入。"""
    idx = [i for i, a in enumerate(answers) if a]
    if not idx:
        return [-1.0] * len(answers)
    vecs = _embed_retry([answers[i] for i in idx] + [ref])
    ref_vec = vecs[-1]
    out = [-1.0] * len(answers)
    for i, v in zip(idx, vecs[:-1]):
        out[i] = cosine(v, ref_vec)
    return out


def pool_report(answers: list[str | None], ref: str) -> dict:
    """一组直接回答的 oracle 评估：逐答案 sim、最佳答案、平均 sim、≥0.8 占比。"""
    sims = score_answers(answers, ref)
    best_i = max(range(len(sims)), key=lambda i: sims[i]) if sims else None
    valid_sims = [s for a, s in zip(answers, sims) if a]
    return {
        "answers": answers,
        "sims": [round(s, 4) for s in sims],
        "best": answers[best_i] if best_i is not None else None,
        "best_sim": round(sims[best_i], 4) if best_i is not None else None,
        "mean_sim": round(sum(valid_sims) / len(valid_sims), 4) if valid_sims else None,
        "frac_ge_08": round(sum(1 for s in sims if s >= 0.8) / len(sims), 4) if sims else None,
    }


# ---------------------------------------------------------------- 搜索
def run_case(case: str, dataset, dataset_dir: Path, model_alias: str, tools_path: str,
             temperature: float | None, max_steps: int, n: int, m: int,
             tau_stop: float) -> dict:
    search = Search(case, dataset, dataset_dir, model_alias, tools_path, temperature)
    target = dataset.targets.get(case)
    turn_target = target.turns.get("t1", {}) if target else {}
    reference = (turn_target.get("correct_answer_text") or "").strip() or None

    log: list[dict] = []
    final_answer = None
    stop = "max_steps"
    best_ever = {"answer": None, "sim": -2.0, "where": None}

    def track_best(answers, sims, where):
        for a, s in zip(answers, sims):
            if a and s > best_ever["sim"]:
                best_ever.update(answer=a, sim=round(s, 4), where=where)

    for step in range(1, max_steps + 1):
        # ---- 1. 当前状态直接回答 M 次，与标准答案算 sim ----
        pool = pool_report(direct_answers(model_alias, temperature, search.state, m), reference)
        track_best(pool["answers"], pool["sims"], f"step{step}/pool")
        print(f"  [步 {step}] pool 最佳 sim={pool['best_sim']}  mean={pool['mean_sim']}  "
              f"≥0.8占比={pool['frac_ge_08']}  best={str(pool['best'])[:40]!r}", flush=True)

        row = {"step": step, "pool": pool, "candidates": None, "candidate_scores": None,
               "candidate_best_answers": None, "answer_votes": None,
               "chosen_index": None, "state_delta": None}
        log.append(row)

        if pool["best_sim"] is not None and pool["best_sim"] >= tau_stop:
            final_answer = pool["best"]
            stop = "oracle_hit"
            print(f"  ★ 命中阈值：sim={pool['best_sim']} → {final_answer!r}", flush=True)
            break

        # ---- 2. 采样 N 个动作候选；作答候选按自身 sim 直接打分 ----
        cands = search.ask_n(n=n)
        answer_votes = [diagnosis_of(c) for c in cands if not c.get("tool_calls")]
        row["candidates"] = [action_text(c) for c in cands]
        row["answer_votes"] = answer_votes

        # 作答候选也可能直接命中阈值（先验命中最省事）
        ans_sim = {}
        if answer_votes:
            for c in cands:
                if not c.get("tool_calls"):
                    d = diagnosis_of(c)
                    ans_sim[id(c)] = score_answers([d], reference)[0] if d else -1.0
            track_best([diagnosis_of(c) for c in cands if not c.get("tool_calls")],
                       list(ans_sim.values()), f"step{step}/answer_candidate")
            hit = [c for c in cands if not c.get("tool_calls") and ans_sim[id(c)] >= tau_stop]
            if hit:
                final_answer = diagnosis_of(hit[0])
                stop = "oracle_hit"
                print(f"  ★ 作答候选命中阈值：sim={ans_sim[id(hit[0])]:.4f} → {final_answer!r}",
                      flush=True)
                break

        # ---- 3. 展开：工具候选执行后 rollout 直接回答 M 次，score=平均 sim ----
        def expand(i: int):
            cand = cands[i]
            if not cand.get("tool_calls"):
                # 作答候选：score=自身 sim 仅作展示/记录；st=None 不参与前进选择
                return i, None, ans_sim.get(id(cand), -1.0), diagnosis_of(cand)
            st = search.execute(search.state, cand)
            rpool = pool_report(direct_answers(model_alias, temperature, st, m), reference)
            track_best(rpool["answers"], rpool["sims"], f"step{step}/rollout#{i}")
            score = rpool["mean_sim"] if rpool["mean_sim"] is not None else -1.0
            return i, st, score, rpool["best"]

        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(expand, range(n)))

        scores = [None] * n
        best_answers = [None] * n
        scored = []
        for i, st, score, best in results:
            scores[i] = round(score, 4)
            best_answers[i] = best
            scored.append((score, i, st))
        row["candidate_scores"] = scores
        row["candidate_best_answers"] = best_answers
        print(f"      候选 score: {scores}", flush=True)

        tool_scored = [(s, i, st) for s, i, st in scored if st is not None]
        if not tool_scored:
            final_answer = pool["best"]
            stop = "no_tool_candidates"
            print("  → 无工具候选可前进，以当前 pool 最佳作答", flush=True)
            break

        tool_scored.sort(key=lambda t: t[0], reverse=True)   # score 降序；ties 取索引小者
        best_score, best_i, best_state = tool_scored[0]
        print(f"  → 选 score={best_score:.4f} 的候选 #{best_i}"
              f"（该方向 rollout 最佳: {str(best_answers[best_i])[:40]!r}）", flush=True)
        row.update(chosen_index=best_i, state_delta=best_state[len(search.state):])
        search.state = best_state

    if final_answer is None:
        final_answer = log[-1]["pool"]["best"] if log else None

    return {
        "case": case,
        "stop": stop,
        "prediction": final_answer,
        "steps": len(log),
        "oracle": True,
        "best_ever": best_ever,
        "system_prompt": SYSTEM,
        "log": log,
        "trajectory": build_trajectory(search.state),
        "reference": reference,
        "reference_choice": (turn_target.get("answer") or {}).get("choice"),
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
    be = row.get("best_ever") or {}
    row["best_ever_f1"] = round(token_f1(be.get("answer"), ref), 4) if be.get("answer") and ref else 0.0
    return row


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, spec: str = ".4f") -> str:
    return "  n/a" if value is None else format(value, spec)


def main() -> int:
    _load_dotenv()
    os.environ.setdefault("AMA_VISION_MODEL", C.VISION_MODEL)
    os.environ.setdefault("AMA_VISION_CONFIG", C.VISION_CONFIG)
    ap = argparse.ArgumentParser(
        description="Oracle 引导搜索（选择信号含标准答案泄漏，仅作搜索上限/数据筛选）")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--temperature", type=float, default=C.TEMPERATURE,
                    help="覆盖温度；不给则用 ama.json 别名自带值")
    ap.add_argument("--tools", default=DEFAULT_TOOLS)
    ap.add_argument("--n", type=int, default=N, help="每步动作候选采样数")
    ap.add_argument("--m", type=int, default=M, help="直接回答评估采样数")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--tau-stop", type=float, default=TAU_STOP,
                    help="pool 最佳 sim ≥ τ 即停止")
    ap.add_argument("--limit", type=int, default=C.default("oracle_select", "limit"),
                    help="取数据集前 N 个 case")
    ap.add_argument("--cases", nargs="*", help="显式 case id 列表（覆盖 --limit）")
    ap.add_argument("--workers", type=int, default=C.default("oracle_select", "workers"))
    a = ap.parse_args()

    dataset_dir = Path(a.dataset)
    dataset = load_dataset(dataset_dir, with_targets=True)
    cases = a.cases or [ep.id for ep in dataset.episodes[:a.limit]]
    print(f"cases={len(cases)}  model={a.model}  temp={a.temperature}  tools={a.tools or '(none)'}  "
          f"images=tool_only  n={a.n}  m={a.m}  max_steps={a.max_steps}  tau_stop={a.tau_stop}  "
          f"workers={a.workers}", flush=True)
    print("!! oracle 模式：选择信号使用标准答案，结果只作搜索上限/数据筛选，不可与无 oracle 基线对比 !!",
          flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out = OUT_DIR / f"oracle_{stamp}.jsonl"
    print(f"日志(流式): {out}\n", flush=True)

    order = {case: i for i, case in enumerate(cases)}
    rows: list[dict] = []
    with out.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures = {ex.submit(run_case, c, dataset, dataset_dir, a.model, a.tools,
                             a.temperature, a.max_steps, a.n, a.m, a.tau_stop): c for c in cases}
        for fut in as_completed(futures):
            case = futures[fut]
            try:
                row = score(fut.result())
            except Exception as exc:                            # noqa: BLE001
                row = {"case": case, "stop": "error", "error": f"{type(exc).__name__}: {exc}",
                       "prediction": None, "reference": None, "oracle": True,
                       "f1": 0.0, "semantic_similarity": None}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            sim = row.get("semantic_similarity")
            print(f"[{len(rows)}/{len(cases)}] {case:<14} 步数={row.get('steps', '?')} "
                  f"stop={row.get('stop')}  F1={row['f1']:.3f}  sim="
                  f"{'  n/a' if sim is None else f'{sim:.3f}'}  "
                  f"best_ever={str((row.get('best_ever') or {}).get('answer'))[:30]!r}  "
                  f"pred={str(row.get('prediction'))[:35]!r}", flush=True)

    rows.sort(key=lambda r: order.get(r["case"], 1 << 30))
    print("\n" + "=" * 78)
    for row in rows:
        sim = row["semantic_similarity"]
        print(f"{row['case']:<14} F1={row['f1']:.3f}  sim="
              f"{'  n/a' if sim is None else f'{sim:.3f}'}  "
              f"best_ever(F1={row.get('best_ever_f1', 0):.3f})  "
              f"pred={str(row.get('prediction'))[:38]!r}  ref={str(row.get('reference'))[:30]!r}")
    print("-" * 78)
    answered = sum(1 for r in rows if r.get("prediction"))
    print(f"作答 {answered}/{len(rows)}   平均 F1={_fmt(_mean([r['f1'] for r in rows]))}   "
          f"平均语义相似度={_fmt(_mean([r['semantic_similarity'] for r in rows]))}   "
          f"平均步数={_fmt(_mean([float(r.get('steps', 0)) for r in rows]), '.2f')}   "
          f"best_ever 平均 F1={_fmt(_mean([r.get('best_ever_f1') for r in rows]))}")
    print(f"日志: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
