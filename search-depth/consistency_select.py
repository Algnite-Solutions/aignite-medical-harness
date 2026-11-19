"""一致性选择搜索（不训练）。题面/契约与 plain_diagnosis 完全对齐，唯一差别是搜索。

与 plain_diagnosis 的关系
------------------------
两者用**同一份** system prompt（config.SYSTEM_DIAGNOSIS）、同样隐藏 options、同样 tool_only
图像路由、同样 medical_tools、同样输出病名、同样用 token F1 + 句向量语义相似度打分。
差别只在决策方式：
- plain_diagnosis：一条轨迹走到答案；
- 本脚本：每一步采样 N 个候选动作，用「这些动作文本自身的一致性置信度」评估，
  选让 |Δ置信度| 最大（上升下降都算）的候选往前走，直到出现多数票作答。

方法
----
1. 当前状态采样 N 次 → N 个候选动作；confidence = 这 N 条动作文本嵌入的两两余弦均值
2. 对每个候选：执行其工具 → 新状态再采样 N 次 → 得该候选的置信度；
   作答候选（无工具调用）是吸收态，置信度直接记 1.0，使其参与下一步选择
   （2026-10-18 修复：旧版作答候选 conf=None 被排除，正确作答可能被丢弃——Case mtvqa-10525）
3. Δ_i = |conf_i − conf_now|，选 |Δ| 最大的候选前进
4. 停止：某步 >= 2 个候选给出诊断，且诊断为多数票

记录：runs/consistency_<时间戳>.jsonl，一行一个 case，包含每一步的候选/Δ/rollout
（都存完整的 assistant 消息，含 tool_calls 与参数）、工具返回、以及最终轨迹。

用法
----
    python consistency_select.py --limit 20
    python consistency_select.py --cases mtvqa-10017 mtvqa-10025 --n 4 --max-steps 10
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                                          # noqa: E402
import endpoints as EP                                      # noqa: E402
from plain_diagnosis import (                               # noqa: E402
    _load_dotenv, build_trajectory, cosine, embed, extract_diagnosis,
    semantic_similarity, token_f1,
)

from ama.data import Turn, load_dataset                     # noqa: E402
from ama.model import Model, content                        # noqa: E402
from ama.runner import render                               # noqa: E402
from ama.tools import load_tools                            # noqa: E402

# ---------------------------------------------------------------- 默认设置（统一来自 config.py）
DEFAULT_MODEL = C.MODEL
DEFAULT_DATASET = C.DATASET
DEFAULT_TOOLS = C.default("consistency_select", "tools")
SYSTEM = C.default("consistency_select", "system")          # 与 plain_diagnosis 同一份
N = C.default("consistency_select", "n")
MIN_VOTES = C.default("consistency_select", "min_votes")
MAX_STEPS = C.default("consistency_select", "max_steps")
OUT_DIR = C.RUNS_DIR


# ---------------------------------------------------------------- 动作文本与置信度
def action_text(msg: dict) -> str:
    """一次动作的可读文本——这是被嵌入的东西。"""
    calls = msg.get("tool_calls") or []
    if not calls:
        return "final diagnosis " + str(extract_diagnosis(msg.get("content")) or "")[:300]
    parts = []
    for t in calls:
        try:
            args = json.loads(t["function"]["arguments"])
        except Exception:                                   # noqa: BLE001
            args = {}
        value = (args.get("query") or args.get("condition") or args.get("pmcid")
                 or args.get("image_ids") or "")
        parts.append(f"{t['function']['name']}: {value}")
    return " ; ".join(parts)


def confidence(msgs: list[dict]) -> float:
    """一批采样的置信度 = 它们嵌入后的两两余弦均值。"""
    vecs = embed([action_text(m) for m in msgs])
    pairs = [cosine(vecs[i], vecs[j]) for i, j in itertools.combinations(range(len(vecs)), 2)]
    return sum(pairs) / len(pairs) if pairs else 0.0


def diagnosis_of(msg: dict) -> str | None:
    """从一次动作里抽诊断名（不是作答就返回 None）。"""
    if msg.get("tool_calls"):
        return None
    return extract_diagnosis(msg.get("content") or "")


def _norm(value: str) -> str:
    """多数票比较用的归一化键：忽略大小写、标点与空白差异。"""
    return re.sub(r"[^a-z0-9]+", " ", (value or "").lower()).strip()


# ---------------------------------------------------------------- 搜索
class Search:
    def __init__(self, case: str, dataset, dataset_dir: Path, model_alias: str,
                 tools_path: str, temperature: float | None = None):
        self.model_alias = model_alias
        self.temperature = temperature
        self.case = case
        episode = dataset.select(episode_id=case)[0]
        turn = episode.turns[0]
        self.tools = {t.name: t for t in load_tools(tools_path or None,
                                                    dataset_dir=dataset_dir, episode_id=case)}
        self.defs = [t.definition() for t in self.tools.values()]
        # 与 plain_diagnosis 一致：隐藏 options，图像不进 prompt（tool_only）。
        hidden = Turn(id=turn.id, evidence=[e for e in turn.evidence if e.id != "options"])
        self.state = [{"role": "system", "content": SYSTEM},
                      {"role": "user",
                       "content": content(render(hidden, Path(dataset_dir),
                                                 tools=list(self.tools.values()),
                                                 model_sees_images=False))}]

    def ask(self, state=None) -> dict:
        # 主模型调用在多副本间轮转（EP 未配置别名时回退到 self.model_alias）。
        m = C.apply_temperature(
            Model.from_config(EP.next_alias(self.model_alias), C.CONFIG_PATH, timeout=600),
            self.temperature)
        reply = m.complete(state if state is not None else self.state, tools=self.defs)
        reply.setdefault("role", "assistant")
        return reply

    def ask_n(self, state=None, n: int = N) -> list[dict]:
        with ThreadPoolExecutor(max_workers=n) as ex:
            return list(ex.map(lambda _: self.ask(state), range(n)))

    def execute(self, state: list[dict], msg: dict) -> list[dict]:
        """执行一次动作里的工具调用，返回扩展后的状态。"""
        new = state + [msg]
        for call in msg.get("tool_calls") or []:
            name = call["function"]["name"]
            try:
                res = self.tools[name].invoke(call["function"]["arguments"])
                text = res.text or "done"
                if res.evidence_ids:
                    text += "\nCiteable evidence IDs: " + json.dumps(res.evidence_ids)
            except Exception as exc:                        # noqa: BLE001
                text = json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False)
            new.append({"role": "tool", "tool_call_id": call["id"], "content": text})
        return new


def run_case(case: str, dataset, dataset_dir: Path, model_alias: str, tools_path: str,
             temperature: float | None, max_steps: int, n: int, min_votes: int = MIN_VOTES) -> dict:
    search = Search(case, dataset, dataset_dir, model_alias, tools_path, temperature)
    log: list[dict] = []
    final_answer = None
    fallback_answer = None   # 兜底：最近一步出现过的多数票作答（修复后 all_final 分支不再触发）
    stop = "max_steps"

    for step in range(1, max_steps + 1):
        cands = search.ask_n(n=n)
        conf_now = confidence(cands)
        diags = [d for d in (diagnosis_of(c) for c in cands) if d]
        votes = collections.Counter(_norm(d) for d in diags)
        top = votes.most_common(1)[0] if votes else None
        first_by_key = {_norm(d): d for d in diags}
        if top:
            fallback_answer = first_by_key.get(top[0], top[0])
        print(f"  [步 {step}] 置信度={conf_now:.3f}  候选 {len(set(action_text(c) for c in cands))} 种"
              f"  作答 {len(diags)}/{n}" + (f"  票数 {dict(votes)}" if votes else ""), flush=True)

        row = {"step": step, "confidence": conf_now, "n_answer": len(diags),
               "votes": dict(votes), "candidates": [action_text(c) for c in cands],
               "candidate_messages": cands,
               "chosen_index": None, "delta_chosen": None,
               "candidate_deltas": None, "candidate_confs": None, "candidate_rollouts": None,
               "state_delta": None}
        log.append(row)

        if len(diags) >= min_votes and top and top[1] * 2 > len(diags):
            final_answer = first_by_key.get(top[0], top[0])
            stop = "majority_answer"
            print(f"  ★ 停止：{len(diags)} 条作答（≥{min_votes}），多数票 = {final_answer}", flush=True)
            break

        def expand(i: int):
            cand = cands[i]
            st = search.execute(search.state, cand)
            if not cand.get("tool_calls"):
                # 作答候选是吸收态：置信度记 1.0（完全自洽），使其可被 |Δ| 选择选中。
                # 旧版返回 None 直接排除——mtvqa-10525 里正确答案 Endoleak 曾因此被丢弃，
                # 搜索反而追着 Δ 最大的错误检索跑偏（metastatic breast cancer）。
                return i, st, 1.0, [cand]
            nxt = search.ask_n(st, n=n)
            return i, st, confidence(nxt), nxt

        with ThreadPoolExecutor(max_workers=n) as ex:
            results = list(ex.map(expand, range(n)))

        cand_deltas = [None] * n
        cand_confs = [None] * n
        cand_rolls = [None] * n
        scored = []
        for i, st, conf_i, rolls in results:
            cand_rolls[i] = rolls
            if conf_i is None:
                continue
            cand_deltas[i] = round(abs(conf_i - conf_now), 4)
            cand_confs[i] = round(conf_i, 4)
            scored.append((abs(conf_i - conf_now), i, st, conf_i))
        row.update(candidate_deltas=cand_deltas, candidate_confs=cand_confs,
                   candidate_rollouts=cand_rolls)

        if not scored:
            final_answer = first_by_key.get(top[0]) if top else None
            stop = "all_final"
            print("  → 所有候选都是作答", flush=True)
            break

        scored.sort(key=lambda t: t[0], reverse=True)   # Δ 降序；稳定排序，ties 取索引小的候选
        best_delta, best_i, best_state, best_conf = scored[0]
        print(f"  → 选 Δ={best_delta:.3f} 的候选 #{best_i}（新置信度 {best_conf:.3f}）", flush=True)
        row.update(chosen_index=best_i, delta_chosen=best_delta,
                   state_delta=best_state[len(search.state):])
        search.state = best_state

    if final_answer is None:
        final_answer = fallback_answer

    target = dataset.targets.get(case)
    turn_target = target.turns.get("t1", {}) if target else {}
    frozen = sum(1 for r in log if r["candidate_deltas"]
                 and all((d or 0) == 0 for d in r["candidate_deltas"]))
    return {
        "case": case,
        "stop": stop,
        "prediction": final_answer,
        "steps": len(log),
        "frozen_steps": frozen,
        "system_prompt": SYSTEM,
        "log": log,
        "trajectory": build_trajectory(search.state),
        "reference": (turn_target.get("correct_answer_text") or "").strip() or None,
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
    return row


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _fmt(value: float | None, spec: str = ".4f") -> str:
    """均值可能全是 None（如所有题都没作答），格式化时兜底。"""
    return "  n/a" if value is None else format(value, spec)


def main() -> int:
    _load_dotenv()
    os.environ.setdefault("AMA_VISION_MODEL", C.VISION_MODEL)
    os.environ.setdefault("AMA_VISION_CONFIG", C.VISION_CONFIG)
    ap = argparse.ArgumentParser(description="一致性选择搜索（题面/契约对齐 plain_diagnosis）")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL],
                    help="模型别名；给多个则在这些副本间轮转（如 qwen35-t10 qwen35-t10-b = 8000/8001）")
    ap.add_argument("--temperature", type=float, default=C.TEMPERATURE,
                    help="覆盖温度；不给则用 ama.json 别名自带值")
    ap.add_argument("--tools", default=DEFAULT_TOOLS)
    ap.add_argument("--n", type=int, default=N, help="每步采样数")
    ap.add_argument("--min-votes", type=int, default=MIN_VOTES,
                    help="作答候选数达到该值且严格过半一致 → 多数票终止（4 = 与 oracle 同口径）")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--limit", type=int, default=C.default("consistency_select", "limit"),
                    help="取数据集前 N 个 case")
    ap.add_argument("--cases", nargs="*", help="显式 case id 列表（覆盖 --limit）")
    ap.add_argument("--workers", type=int, default=C.default("consistency_select", "workers"))
    a = ap.parse_args()

    EP.set_aliases(a.models)
    EP.enable_vision_round_robin(C.VISION_CONFIG)
    dataset_dir = Path(a.dataset)
    dataset = load_dataset(dataset_dir, with_targets=True)
    cases = a.cases or [ep.id for ep in dataset.episodes[:a.limit]]
    print(f"cases={len(cases)}  models={','.join(a.models)}  temp={a.temperature}  "
          f"tools={a.tools or '(none)'}  images=tool_only  n={a.n}  min_votes={a.min_votes}  "
          f"max_steps={a.max_steps}  workers={a.workers}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out = OUT_DIR / f"consistency_{stamp}.jsonl"
    print(f"日志(流式): {out}\n", flush=True)

    order = {case: i for i, case in enumerate(cases)}
    rows: list[dict] = []
    with out.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures = {ex.submit(run_case, c, dataset, dataset_dir, a.models[0], a.tools,
                             a.temperature, a.max_steps, a.n, a.min_votes): c for c in cases}
        for fut in as_completed(futures):
            case = futures[fut]
            try:
                row = score(fut.result())
            except Exception as exc:                            # noqa: BLE001
                row = {"case": case, "stop": "error", "error": f"{type(exc).__name__}: {exc}",
                       "prediction": None, "reference": None,
                       "f1": 0.0, "semantic_similarity": None}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            sim = row.get("semantic_similarity")
            print(f"[{len(rows)}/{len(cases)}] {case:<14} 步数={row.get('steps', '?')} "
                  f"stop={row.get('stop')}  F1={row['f1']:.3f}  sim="
                  f"{'  n/a' if sim is None else f'{sim:.3f}'}  "
                  f"pred={str(row.get('prediction'))[:40]!r}", flush=True)

    rows.sort(key=lambda r: order.get(r["case"], 1 << 30))
    print("\n" + "=" * 78)
    for row in rows:
        sim = row["semantic_similarity"]
        print(f"{row['case']:<14} F1={row['f1']:.3f}  sim="
              f"{'  n/a' if sim is None else f'{sim:.3f}'}  "
              f"步数={row.get('steps')}  "
              f"pred={str(row.get('prediction'))[:40]!r}  ref={str(row.get('reference'))[:30]!r}")
    print("-" * 78)
    answered = sum(1 for r in rows if r.get("prediction"))
    print(f"作答 {answered}/{len(rows)}   平均 F1={_fmt(_mean([r['f1'] for r in rows]))}   "
          f"平均语义相似度={_fmt(_mean([r['semantic_similarity'] for r in rows]))}   "
          f"平均步数={_fmt(_mean([float(r.get('steps', 0)) for r in rows]), '.2f')}")
    print(f"日志: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())