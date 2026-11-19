"""Offline depth versus committed Agent rounds; never invokes models or rescoring."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(rows):
    def stats(values):
        return {"mean": statistics.mean(values), "median": statistics.median(values),
                "min": min(values), "max": max(values), "sum": sum(values)} if values else None
    return {"n": len(rows), "stops": dict(Counter(r["stop"] for r in rows)),
            **{field: stats([r[field] for r in rows]) for field in
               ["steps", "selection_rounds", "committed_tool_calls", "model_requests"]}}


def compare(rows_by_depth, cases, before, after, rng):
    delta = np.array([rows_by_depth[after][c]["steps"] - rows_by_depth[before][c]["steps"] for c in cases])
    boot = delta[rng.integers(0, len(delta), size=(20000, len(delta)))].mean(axis=1)
    return {"before_depth": before, "after_depth": after, "n": len(cases),
            "mean_step_change": float(delta.mean()), "median_step_change": float(np.median(delta)),
            "paired_case_bootstrap_95_ci": np.quantile(boot, [.025, .975]).tolist(),
            "shorter": int((delta < 0).sum()), "same": int((delta == 0).sum()), "longer": int((delta > 0).sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    study = args.study.resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or study / "analyses" / ("agent_rounds_depth_" + stamp)
    out.mkdir(parents=True, exist_ok=False)
    sources = [study / "run/results.json", study / "plan.json", study / "run/summary.json"]
    before_sha = {str(p): digest(p) for p in sources}
    original = json.loads(sources[0].read_text())
    plan = json.loads(sources[1].read_text())
    assert len(original) == 450 and plan["repeats"] == 1
    assert plan["depths"] == [1, 2, 3]
    assert len({(r["metric"], r["depth"], r["case_id"], r["repeat"]) for r in original}) == 450
    rows, verification, source_results = [], [], {}
    for r in original:
        assistant_steps = sum(m["role"] == "assistant" for m in r["history"])
        checkpoint_steps = sum(c["committed_actions"] for c in r["checkpoints"])
        assert assistant_steps == checkpoint_steps == r["steps"]
        result_path = study / "run" / r["attempt_path"] / "result.json"
        saved = json.loads(result_path.read_text())
        assert saved == r, result_path
        source_results[str(result_path)] = digest(result_path)
        verification.append({"case_id": r["case_id"], "metric": r["metric"], "depth": r["depth"],
                             "steps": r["steps"], "assistant_messages": assistant_steps,
                             "sum_committed_actions": checkpoint_steps})
        rows.append({key: r[key] for key in ["case_id", "metric", "depth", "repeat", "stop", "steps", "model_requests"]} |
                    {"selection_rounds": len(r["checkpoints"]),
                     "committed_tool_calls": sum(len(m.get("tool_calls") or []) for m in r["history"] if m["role"] == "assistant")})

    groups, matched = [], []
    rng = np.random.default_rng(20261026)
    for metric in plan["metrics"]:
        by = {d: {r["case_id"]: r for r in rows if r["metric"] == metric and r["depth"] == d} for d in plan["depths"]}
        assert all(set(by[d]) == set(plan["case_ids"]) for d in plan["depths"])
        for d in plan["depths"]:
            rr = list(by[d].values())
            groups.append({"metric": metric, "depth": d, "all_50": describe(rr),
                           "final_answer_only": describe([r for r in rr if r["stop"] == "final_answer"])})
        cases = sorted(set.intersection(*[{c for c, r in by[d].items() if r["stop"] == "final_answer"} for d in plan["depths"]]))
        matched.append({"metric": metric, "n": len(cases), "case_ids": cases,
                        "depths": {str(d): describe([by[d][c] for c in cases]) for d in plan["depths"]},
                        "comparisons": [compare(by, cases, a, b, rng) for a, b in [(1, 2), (2, 3), (1, 3)]],
                        "strictly_decreasing_cases": sum(by[1][c]["steps"] > by[2][c]["steps"] > by[3][c]["steps"] for c in cases),
                        "nonincreasing_cases": sum(by[1][c]["steps"] >= by[2][c]["steps"] >= by[3][c]["steps"] for c in cases)})

    common_all = [c for c in plan["case_ids"] if all(r["stop"] == "final_answer" for r in rows if r["case_id"] == c)]
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "study": str(study),
               "definitions": {"steps": "Committed main-Agent assistant messages, including terminal answer; excludes discarded branches, probes, and vision responses.",
                               "selection_rounds": "Completed checkpoints selecting and committing a candidate block.",
                               "model_requests": "All provider API attempts, including main Agent, probes, vision, discarded branches and transport retries.",
                               "primary_population": "Within each metric, the same cases with stop=final_answer at all three depths; this is completion, not diagnostic correctness.",
                               "bootstrap": "20000 paired-case resamples; seed 20261026; exploratory unadjusted intervals."},
               "original_settings": {"case_count": 50, "repeats": 1, "tools": plan["tools"], "settings": plan["settings"]},
               "all_groups": groups, "matched_completed_cases": matched,
               "all_nine_groups_completed_sensitivity": {"n_cases": len(common_all), "case_ids": common_all,
                   "depths": {str(d): describe([r for r in rows if r["depth"] == d and r["case_id"] in common_all]) for d in plan["depths"]}},
               "limitations": ["50 historical no_viable_branches outcomes are not early successful diagnoses.",
                               "One trajectory per case and setting; no shared random seed pairing.",
                               "Different completed subsets across metrics; no cross-metric pooled primary estimate.",
                               "Overnight uses old literal answer concentration, 4 candidates, 32 probes, four tools; not the current semantic 8x8 UI configuration.",
                               "Fewer selections is partly mechanical with larger commit blocks; not equivalent to fewer Agent actions or better diagnoses.",
                               "Mixed hardware, outages and changing parallel load prevent a clean wall-clock speed comparison."]}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (out / "per_run.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    with (out / "per_run.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / "verification.json").write_text(json.dumps({"all_450_history_and_checkpoint_counts_agree": True,
        "all_450_aggregate_rows_equal_original_attempt_results": True, "checks": verification}, indent=2))
    assert before_sha == {str(p): digest(p) for p in sources}
    assert all(digest(Path(p)) == sha for p, sha in source_results.items())
    (out / "source_checksums.json").write_text(json.dumps(before_sha | source_results, indent=2))
    shutil.copy2(__file__, out / "analysis_source.py")
    labels = {"answer_concentration": "答案集中度（字面）", "evidence_sufficiency": "自报告证据充分度", "oracle_similarity": "Oracle 相似度"}
    report = ["# Depth 与 Agent 轮数", "", "仅离线读取450条原结果，没有调用模型或改写评分。主表使用各metric内三个depth均正常作答的相同病例；正常作答不代表诊断正确。", "",
              "Agent步数=最终提交历史中的assistant消息数，含终止回答；不计未选候选、评分探针和视觉专家。", "",
              "| Metric | 配对病例 | d1平均步数 | d2平均步数 | d3平均步数 | d3−d1 |", "|---|---:|---:|---:|---:|---:|"]
    for m in matched:
        values = [m["depths"][str(d)]["steps"]["mean"] for d in [1, 2, 3]]
        report.append(f"| {labels[m['metric']]} | {m['n']} | " + " | ".join(f"{v:.2f}" for v in values) + f" | {values[2]-values[0]:+.2f} |")
    report += ["", "## 配对变化", ""]
    for m in matched:
        c = m["comparisons"][-1]; lo, hi = c["paired_case_bootstrap_95_ci"]
        report.append(f"- {labels[m['metric']]}：d3比d1短{c['shorter']}例、相同{c['same']}例、长{c['longer']}例；平均差{c['mean_step_change']:+.2f}步，探索性配对bootstrap 95%区间[{lo:+.2f}, {hi:+.2f}]。")
    report += ["", "## 平均搜索选择轮数（相同配对病例）", "", "| Metric | d1 | d2 | d3 |", "|---|---:|---:|---:|"]
    for m in matched:
        report.append(f"| {labels[m['metric']]} | " + " | ".join(f"{m['depths'][str(d)]['selection_rounds']['mean']:.2f}" for d in [1, 2, 3]) + " |")
    report += ["", "## 全部50例原始平均步数（含故障，不能当成功效率）", "", "| Metric | d1 | d2 | d3 |", "|---|---:|---:|---:|"]
    for metric in plan["metrics"]:
        report.append(f"| {labels[metric]} | " + " | ".join(f"{next(g for g in groups if g['metric']==metric and g['depth']==d)['all_50']['steps']['mean']:.2f}" for d in [1, 2, 3]) + " |")
    report += ["", "## 解释与限制", "", "不能概括为depth越大Agent步数越少。字面集中度均值下降，但个体有升有降；证据充分度d2、d3均比d1长；Oracle非单调。选择轮数普遍下降，部分是每次提交更长动作块的直接结果。", "", "昨晚是4候选×32评分、四工具、旧字面集中度；不是今天的语义集中度8×8。50条历史故障保留在原结果中，仅本分析主表剔除未正常作答者。各设置每例仅跑一次，病例配对没有共享随机种子；不据此声称加深搜索导致更早作答或准确率提高。", ""]
    (out / "REPORT.md").write_text("\n".join(report))
    (out / "checksums.json").write_text(json.dumps({p.name: digest(p) for p in out.iterdir() if p.is_file()}, indent=2))
    print(out.resolve())
    print("\n".join(report))


if __name__ == "__main__":
    main()
