"""普通 agent 基线（无搜索、无一致性）：隐藏选项，直接让模型说出诊断。

与 consistency_select.py 的区别
-----------------------------
- 不做任何搜索/采样，单条轨迹：一次 chat 出结果；
- 题目里的 A–E 选项文本被剔除，模型只能自己下诊断（开放诊断，不是选字母）；
- 输出为一行纯文本 `Final diagnosis: <诊断>`，而不是选项字母或任何 XML/LaTeX 标记。

打分
----
对每题把预测病情与 targets.jsonl 的 correct_answer_text 比较：
- token F1（SQuAD 式词重叠）
- 语义相似度（句向量余弦，走 AMA_EMBED_URL）

记录
----
每题一行 JSONL，除分数外完整保留该题轨迹：system prompt、逐步 assistant 文本（含推理）、
每次 tool_call 的名字与参数、每个工具的返回文本，以及逐次模型调用的耗时与用量
（字段：trajectory / model_call_log / tool_calls / system_prompt）。

用法
----
    python plain_diagnosis.py --limit 20
    python plain_diagnosis.py --cases mtvqa-10017 mtvqa-10025 --model qwen35-t10
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C                              # noqa: E402
import endpoints as EP                          # noqa: E402

from ama.agent import Agent                     # noqa: E402
from ama.data import Turn, load_dataset         # noqa: E402
from ama.model import Model                     # noqa: E402
from ama.runner import render                   # noqa: E402
from ama.tools import load_tools                # noqa: E402

# ---------------------------------------------------------------- 默认设置（统一来自 config.py）
DEFAULT_MODEL = C.MODEL
DEFAULT_DATASET = C.DATASET
DEFAULT_TOOLS = C.default("plain_diagnosis", "tools")     # "" = 不挂工具
DEFAULT_SEE_IMAGES = C.default("plain_diagnosis", "images") == "direct"   # False = 图像走工具
MAX_CALLS = C.default("plain_diagnosis", "max_calls")
EMBED_URL = os.environ.get("AMA_EMBED_URL", C.EMBED_URL)
EMBED_MODEL = os.environ.get("AMA_EMBED_MODEL", C.EMBED_MODEL)
OUT_DIR = C.RUNS_DIR

SYSTEM = C.default("plain_diagnosis", "system")   # 提示词正文见 config.py 的 SYSTEM_DIAGNOSIS


def _load_dotenv(path=REPO / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


# ---------------------------------------------------------------- 提取与打分
_FINAL_LINE = re.compile(r"(?im)^\s*(?:\*\*)?final diagnosis(?:\*\*)?\s*[:\-]\s*(.+?)\s*$")
_BOXED = re.compile(r"\\boxed\s*\{([^}]*)\}")
# 模型偶尔把答案裹进工具调用 XML（<tool_call><function=\boxed>…），先剥掉标记再抽答案。
_TOOLCALL_RESIDUE = re.compile(r"</?tool_call>|</?function[^>]*>|</?parameter[^>]*>", re.I)
_THINK = re.compile(r"</?think>", re.I)
_WORD = re.compile(r"[a-z0-9]+")


def strip_reasoning(text: str) -> str:
    """去掉  thinking...</think> 块，保留可见结论。"""
    parts, depth, pos = [], 0, 0
    while pos < len(text):
        m = _THINK.search(text, pos)
        if m is None:
            parts.append(text[pos:])
            break
        parts.append(text[pos:m.start()])
        depth += 1 if m.group().lower() == "think" else -1
        pos = m.end()
    return "".join(parts)


def _clean_diagnosis(value: str) -> str:
    """清掉 markdown/花括号/句点等包裹，留下纯诊断名。"""
    text = (value or "").strip().strip("*").strip().strip("`").strip()
    while text and text[-1] in "}.)":
        text = text[:-1].strip()
    return text[:200]


def extract_diagnosis(reply: str) -> str | None:
    """优先取 `Final diagnosis: X` 行；兼容旧的 `\\boxed{X}`；再退回最后一个非空行。

    先剥掉被误当成工具调用的 XML 残留（`<tool_call>`、`<function=…>`），
    避免把 `<function=\\boxed>X}` 这种脏文本当成诊断名。
    """
    text = _TOOLCALL_RESIDUE.sub(" ", strip_reasoning(reply or ""))
    for pattern in (_FINAL_LINE, _BOXED):
        hits = pattern.findall(text)
        if hits:
            got = _clean_diagnosis(hits[-1])
            if got:
                return got
    for line in reversed([ln.strip() for ln in text.splitlines()]):
        if line:
            got = _clean_diagnosis(line)
            if got:
                return got
    return None


def tokens(value: str) -> list[str]:
    return _WORD.findall((value or "").lower())


def token_f1(pred: str, ref: str) -> float:
    """SQuAD 式 token F1：预测与参考的词袋重叠。"""
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    overlap = sum((collections.Counter(p) & collections.Counter(r)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def embed(texts: list[str]) -> list[list[float]]:
    # 嵌入服务上限 256 token（all-MiniLM-L6-v2）。当前 vLLM 服务端超限直接 400
    # （旧服务端是静默截断），故客户端先按字符保守截断保开头，服务端再兜底。
    texts = [(t or "")[:900] for t in texts]
    out = []
    for i in range(0, len(texts), 32):
        req = urllib.request.Request(EMBED_URL, data=json.dumps(
            {"model": EMBED_MODEL, "input": texts[i:i + 32],
             "truncate_prompt_tokens": 256}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as r:
            out += [row["embedding"] for row in json.loads(r.read())["data"]]
    return out


def cosine(a, b) -> float:
    s = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return s / (na * nb) if na and nb else 0.0


def semantic_similarity(pred: str | None, ref: str | None) -> float | None:
    if not pred or not ref:
        return None
    a, b = embed([pred, ref])
    return cosine(a, b)


# ---------------------------------------------------------------- 单题
def build_trajectory(history: list[dict]) -> list[dict]:
    """把 Agent.history 展开成逐步可读的完整轨迹，保留全部信息。

    每步含 role、文本 content，assistant 步另有 tool_calls（名字 + 已解析参数 + 原始串），
    tool 步有返回文本与 tool_call_id。图像只留路径、不留 base64。
    """
    steps = []
    for msg in history:
        role = msg.get("role")
        step: dict = {"role": role}
        content = msg.get("content")
        if isinstance(content, str):
            step["text"] = content
        elif isinstance(content, list):
            texts = [p.get("text", "") for p in content if p.get("type") == "text"]
            images = [p.get("path") for p in content if p.get("type") == "image"]
            if texts:
                step["text"] = "\n".join(texts)
            if images:
                step["images"] = images
        if msg.get("tool_call_id"):
            step["tool_call_id"] = msg["tool_call_id"]
        calls = msg.get("tool_calls") or []
        if calls:
            step["tool_calls"] = []
            for call in calls:
                fn = call.get("function") or {}
                raw = fn.get("arguments")
                try:
                    args = json.loads(raw)
                except Exception:                           # noqa: BLE001
                    args = None
                step["tool_calls"].append({"id": call.get("id"), "name": fn.get("name"),
                                           "arguments": args, "arguments_raw": raw})
        steps.append(step)
    return steps


def run_case(case: str, dataset, dataset_dir: Path, model_alias: str,
             tools_path: str, temperature: float | None = None,
             see_images: bool = False, max_calls: int = MAX_CALLS) -> dict:
    episode = dataset.select(episode_id=case)[0]
    turn = episode.turns[0]
    # 隐藏选项：剔除 options evidence，模型看不到 A–E。
    hidden = Turn(id=turn.id, evidence=[e for e in turn.evidence if e.id != "options"])
    tools = load_tools(tools_path or None, dataset_dir=dataset_dir, episode_id=case)
    message = render(hidden, dataset_dir, tools=tools, model_sees_images=see_images)

    model = C.apply_temperature(
        Model.from_config(model_alias, C.CONFIG_PATH, timeout=600), temperature)
    agent = Agent(model, system=SYSTEM, tools=tools, max_calls=max_calls)
    row = {"case": case, "termination": "completed", "error": None}
    try:
        reply = agent.chat(message)
        row["error"] = agent.calls[0]["error"] if agent.calls else None
    except Exception as exc:                                    # noqa: BLE001
        reply = None
        row.update(termination="error", error=f"{type(exc).__name__}: {exc}")

    usage = [c["usage"] for c in agent.calls if isinstance(c.get("usage"), dict)]
    # 记录每一步调了哪些工具，便于确认新 prompt 是否真的驱动了工具使用。
    tools_called = [tc.get("function", {}).get("name")
                    for m in agent.history for tc in (m.get("tool_calls") or [])]
    row.update(
        reply=reply,
        prediction=extract_diagnosis(reply) if reply else None,
        tool_calls=tools_called,
        model_calls=len(agent.calls),
        tokens=sum(u.get("total_tokens", 0) for u in usage) if usage else None,
        # ---- 完整轨迹：每步 content / tool_calls(含参数) / tool 返回，全量保留 ----
        system_prompt=SYSTEM,
        trajectory=build_trajectory(agent.history),
        model_call_log=agent.calls,
    )
    target = dataset.targets.get(case)
    turn_target = target.turns.get("t1", {}) if target else {}
    row["reference"] = (turn_target.get("correct_answer_text") or "").strip() or None
    row["reference_choice"] = (turn_target.get("answer") or {}).get("choice")
    return row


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


def main() -> int:
    _load_dotenv()
    # analyze_images 的视觉专家：显式给绝对 config 路径，避免 cwd 不在仓库根时找不到 ama.json。
    os.environ.setdefault("AMA_VISION_MODEL", C.VISION_MODEL)
    os.environ.setdefault("AMA_VISION_CONFIG", C.VISION_CONFIG)
    ap = argparse.ArgumentParser(description="普通 agent：隐藏选项直接输出病情 + F1/语义打分")
    ap.add_argument("--dataset", default=DEFAULT_DATASET)
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL],
                    help="模型别名；给多个则按 case 轮转（如 qwen35-t10 qwen35-t10-b = 8000/8001）")
    ap.add_argument("--temperature", type=float, default=C.TEMPERATURE,
                    help="覆盖温度；不给则用 ama.json 别名自带值")
    ap.add_argument("--tools", default=DEFAULT_TOOLS, help="工具文件；留空表示不挂工具")
    ap.add_argument("--see-images", action="store_true", default=DEFAULT_SEE_IMAGES,
                    help="把图像内联进 prompt；默认 False = 图像走 analyze_images 工具")
    ap.add_argument("--limit", type=int, default=C.default("plain_diagnosis", "limit"),
                    help="取数据集前 N 个 case")
    ap.add_argument("--cases", nargs="*", help="显式 case id 列表（覆盖 --limit）")
    ap.add_argument("--workers", type=int, default=C.default("plain_diagnosis", "workers"))
    ap.add_argument("--max-calls", type=int, default=MAX_CALLS,
                    help="每次 chat 允许的模型调用上限（逐图分析+检索需留足）")
    a = ap.parse_args()

    EP.set_aliases(a.models)
    EP.enable_vision_round_robin(C.VISION_CONFIG)
    # 既不看图又不挂工具 → 模型看不到任何图像，退回内联并告警。
    see_images = a.see_images or not a.tools
    if not see_images and not a.tools:
        print("警告：--tools 为空且未开 --see-images，已退回图像内联。", flush=True)

    dataset_dir = Path(a.dataset)
    dataset = load_dataset(dataset_dir, with_targets=True)
    cases = a.cases or [ep.id for ep in dataset.episodes[:a.limit]]
    print(f"cases={len(cases)}  models={','.join(a.models)}  temp={a.temperature}  "
          f"tools={a.tools or '(none)'}  images={'inline' if see_images else 'tool_only'}  "
          f"max_calls={a.max_calls}", flush=True)

    # 流式写盘：每题跑完立刻 append 一行并打印进度，中断也不丢已完成的题目。
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    out = OUT_DIR / f"plain_diagnosis_{stamp}.jsonl"
    print(f"日志(流式): {out}\n", flush=True)

    order = {case: i for i, case in enumerate(cases)}
    rows: list[dict] = []
    with out.open("w", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures = {ex.submit(run_case, c, dataset, dataset_dir, EP.next_alias(a.models[0]),
                             a.tools, a.temperature, see_images, a.max_calls): c for c in cases}
        for fut in as_completed(futures):
            case = futures[fut]
            try:
                row = score(fut.result())
            except Exception as exc:                            # noqa: BLE001
                row = {"case": case, "termination": "error",
                       "error": f"{type(exc).__name__}: {exc}",
                       "prediction": None, "reference": None,
                       "f1": 0.0, "semantic_similarity": None}
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            sim = row.get("semantic_similarity")
            print(f"[{len(rows)}/{len(cases)}] {case:<14} F1={row['f1']:.3f}  sim="
                  f"{'  n/a' if sim is None else f'{sim:.3f}'}  "
                  f"pred={str(row.get('prediction'))[:40]!r}", flush=True)

    rows.sort(key=lambda r: order.get(r["case"], 1 << 30))
    print("\n" + "=" * 78)
    for row in rows:
        sim = row["semantic_similarity"]
        print(f"{row['case']:<14} F1={row['f1']:.3f}  sim="
              f"{'  n/a' if sim is None else f'{sim:.3f}'}  "
              f"pred={str(row['prediction'])[:44]!r}  ref={str(row['reference'])[:34]!r}")
    print("-" * 78)
    answered = sum(1 for r in rows if r["prediction"])
    print(f"作答 {answered}/{len(rows)}   平均 F1={_mean([r['f1'] for r in rows]):.4f}   "
          f"平均语义相似度={_mean([r['semantic_similarity'] for r in rows]):.4f}")
    print(f"日志: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())