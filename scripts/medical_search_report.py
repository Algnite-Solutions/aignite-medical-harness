"""Summarize saved paired experiments and index all retrieval requests/results."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    lines = ["# 32 例搜索工具配对实验", "", "本报告来自已保存记录；未完成时仅表示进度。",
             "自动标签匹配不等于临床专家复核；非空检索结果不等于有诊断价值。", "",
             "| 模型 | 无工具完成 | 无工具匹配 | 有工具完成 | 有工具匹配 | 实际用工具病例 |",
             "| --- | --- | --- | --- | --- | --- |"]
    details, index, structured = [], ["# 逐次检索索引", "", "请求与返回内容用于人工审查诊断价值。", ""], {}
    review = ["# 答案变化与未完成病例", "", "按自动标签匹配筛选，供人工复核，不自动判定临床对错。", ""]
    settings_seen = None
    for folder in sorted(args.root.iterdir()):
        if not folder.is_dir() or not (folder / "summary.json").exists():
            continue
        settings = read(folder / "settings.json")
        paired_settings = {k: settings[k] for k in ("dataset", "episode_ids", "max_calls", "timeout", "instruction", "source_hashes")}
        if settings_seen is not None and paired_settings != settings_seen:
            raise ValueError("Cohort, prompt, budget or retrieval code differs between models")
        settings_seen = paired_settings
        summary, progress = read(folder / "summary.json"), read(folder / "progress.json")
        for case_id in settings["episode_ids"]:
            base, search = progress.get(f"{case_id}/baseline"), progress.get(f"{case_id}/search")
            if not base or not search:
                continue
            changed = base["metrics"]["diagnosis_accuracy_auto"]["num"] != search["metrics"]["diagnosis_accuracy_auto"]["num"]
            unfinished = any(r["termination"] != "completed" for r in (base, search))
            if not changed and not unfinished:
                continue
            review.extend([f"## {folder.name} / {case_id}", "",
                           "| 组别 | 终止状态 | 自动匹配 | 模型答案 |", "| --- | --- | --- | --- |"])
            for arm, r in (("baseline", base), ("search", search)):
                run = Path(r["run"])
                row = json.loads((run / "decisions.jsonl").read_text().strip())
                decision = row.get("decision") or {}
                answer = json.dumps(decision.get("answer"), ensure_ascii=False)
                review.append(f"| {arm} | {r['termination']} | {r['metrics']['diagnosis_accuracy_auto']['num']} | {cell(answer)} |")
            relative = Path(search["run"]).relative_to(args.root.resolve())
            review.extend(["", f"搜索组调用：`{json.dumps(search['tool_calls'])}`。",
                           f"[完整模型与工具轨迹]({relative}/messages.json)", ""])
        structured[folder.name] = summary
        b, s = summary["baseline"], summary["search"]
        n = b["selected"]
        lines.append(f"| {folder.name} | {b['completed']}/{n} | {b['correct']}/{n} | {s['completed']}/{n} | {s['correct']}/{n} | {s['cases_using_tools']}/{n} |")
        details.extend(["", f"## {folder.name}", "",
                        f"配对结果：`{json.dumps(summary['paired'], ensure_ascii=False)}`。",
                        f"需人工复核：无工具 {b['needs_review']} 例，有工具 {s['needs_review']} 例。",
                        f"累计耗时：无工具 {b['elapsed_seconds']} 秒，有工具 {s['elapsed_seconds']} 秒。",
                        f"累计 token：无工具 {b['total_tokens']}，有工具 {s['total_tokens']}。", ""])
        counts = defaultdict(Counter)
        for key, record in progress.items():
            path = Path(record["run"])
            retrieval_file = path / "retrieval.json"
            if not retrieval_file.exists():
                continue
            calls = read(retrieval_file)
            if not calls:
                continue
            index.extend([f"## {folder.name} / {key}", "",
                          "| 次序 | 工具 | 请求参数 | 返回内容 | 状态 |",
                          "| --- | --- | --- | --- | --- |"])
            for number, call in enumerate(calls, 1):
                counts[call["name"]][call["outcome"]] += 1
                result = call["result"]
                if isinstance(result, list):
                    description = f"{len(result)} 条：" + "; ".join(
                        f"{r.get('title', '')} (PMID={r.get('pmid', '')}, {r.get('year', '')})" for r in result)
                elif isinstance(result, dict) and "sections" in result:
                    description = f"{result.get('title', '')}；章节：" + "; ".join(
                        f"{r.get('id', '')}: {r.get('title', '')}" for r in result["sections"])
                    description += f"；truncated={result.get('truncated')}"
                else:
                    description = json.dumps(result, ensure_ascii=False)
                index.append(f"| {number} | {cell(call['name'])} | {cell(call['arguments'])} | {cell(description)} | {call['outcome']} |")
            relative = retrieval_file.relative_to(args.root.resolve()) if retrieval_file.is_absolute() else retrieval_file
            index.extend(["", f"完整响应：[{relative}]({relative})", ""])
        details.extend(["| 工具 | 非空返回 | 空列表 | 错误或部分失败 |", "| --- | --- | --- | --- |"])
        for name, c in sorted(counts.items()):
            details.append(f"| {name} | {c['nonempty']} | {c['empty']} | {c['error']} |")
    lines.extend(details)
    all_attempted = bool(structured) and all(s[arm]["attempted"] == s[arm]["selected"]
                                            for s in structured.values() for arm in ("baseline", "search"))
    lines.insert(2, "状态：全部计划运行已结束（含调用预算耗尽的运行）。" if all_attempted else "状态：实验进行中。")
    lines.extend(["", "GLM：按用户要求暂不运行，预检返回额度不足（HTTP 429 / 1113）。", "",
                  "对照组只是不提供检索工具；两组都有完整病例信息。两组使用相同任务说明，",
                  "有工具组自主选择是否检索。这里测的是提供工具的效果，不是强制使用工具的效果。", ""])
    (args.root / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    (args.root / "retrieval-index.md").write_text("\n".join(index), encoding="utf-8")
    (args.root / "review-cases.md").write_text("\n".join(review), encoding="utf-8")
    (args.root / "comparison.json").write_text(json.dumps(structured, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines[:9]))


if __name__ == "__main__":
    main()
