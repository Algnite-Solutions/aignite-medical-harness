"""`ama process-eval RUN...`: program checks always, judges only with a model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from .slake_delegated import evaluate


def summary(result: dict) -> str:
    """One screen, in the order of the four parts of the evaluation."""
    lines = []
    aggregate = result["aggregate"]
    judged = "final" in aggregate["part4_final_answer"]

    def row(name: str, item: dict) -> None:
        value = item.get("value")
        lines.append(f"{name:<20} {item.get('pass')}/{item.get('total')}  {'' if value is None else f'{value:.3f}'}")

    def fields(item: dict) -> None:
        for field, counts in item["fields"].items():
            lines.append(f"{'  ' + field:<20} " + "  ".join(f"{label}={count}" for label, count in counts["labels"].items()))

    def decided(name: str, item: dict) -> None:
        if "no" in item:  # a judge: an unsure or disputed judgment is not a no
            row(name, {"pass": item["pass"], "total": item["total"]})
            lines.append(f"{'':<20} no {item['no']}  disputed {item['disputed']}  unsure {item['unsure']}  "
                         f"invalid {item['invalid']}")
            return
        row(name, {"pass": item["pass"], "total": item["pass"] + item["fail"] + item["unknown"],
                   "value": item["pass"] / (item["pass"] + item["fail"] + item["unknown"])
                   if item["pass"] + item["fail"] + item["unknown"] else None})

    one, two = aggregate["part1_delegation"], aggregate["part2_sub_agent"]
    three, four = aggregate["part3_grounding"], aggregate["part4_final_answer"]
    lines.append(f"episodes             {aggregate['episodes']}")
    lines.append("-- 1. main agent: question and delegation")
    delivery = one["delegation"]
    lines.append(f"delegation           attempted {delivery['attempted']}  sealed {delivery['sealed']}  "
                 f"failed {delivery['failed']}  missing {delivery['missing']}")
    row("feasibility", one["feasibility"])
    if "sub_question" in one:
        decided("sub_question", one["sub_question"])
        fields(one["sub_question"])
    lines.append("-- 2. sub-agent: task completion")
    row("engineering", two["engineering"])
    row("required actions", two["required_actions"])
    if "completion" in two:
        decided("completion", two["completion"])
        fields(two["completion"])
    lines.append("-- 3. grounding of what both agents wrote")
    row("traceability", three["traceability"])
    lines.append(f"uncited claims        {three['uncited_claims']}")
    for kind in ("answer", "reasoning", "box"):
        row(f"{kind} traceable", three[kind]["traceable"])
        if judged:
            decided(f"{kind} grounded", three[kind]["grounded"])
    if "inheritance" in three:
        decided("inheritance", three["inheritance"])
        for role, item in three["claim_support"]["by_role"].items():
            decided(f"support ({role})", item)
    lines.append("-- 4. final answer")
    row("rule-correct", four["rule_correct"])
    if judged:
        decided("answer final", four["final"])
        pairs = four["correct_x_grounded"]
        lines.append(f"{'correct x grounded':<20} " + "  ".join(
            f"{name}={pairs.get(name, 0)}" for name in ("correct_grounded", "correct_ungrounded",
                                                         "incorrect_grounded", "incorrect_ungrounded", "undecided")))
    else:
        pairs = four["correct_x_traceable"]
        lines.append(f"{'correct x traceable':<20} " + "  ".join(
            f"{name}={pairs.get(name, 0)}" for name in ("correct_traceable", "correct_untraceable", "undecided")))
    row("output strict", four["completion_status"]["strict_compliance"])
    row("output contract", four["completion_status"]["output_contract"])
    lines.append(f"termination           {json.dumps(four['completion_status']['termination'], ensure_ascii=False)}")
    if four["completion_status"]["reply_notes"]:
        lines.append(f"{'reply notes':<20} {json.dumps(four['completion_status']['reply_notes'])}")
    for name, groups in four["groups"].items():
        lines.append(f"{name:<20} " + "  ".join(
            f"{key}:{group['final']['pass']}/{group['n']}" if judged else f"{key}:{group['rule_correct']}/{group['n']}"
            for key, group in groups.items()))
    place, count = four["localization"], four["counting"]
    mean = f"{place['mIoU']:.3f}" if place["mIoU"] is not None else "-"
    lines.append(f"localization          n={place['n']}  mIoU {mean}  "
                 f"Acc@0.5 {place['acc_at_0_5']['pass']}/{place['acc_at_0_5']['total']}")
    lines.append(f"counting              n={count['n']}  accuracy {count['accuracy']['pass']}/{count['accuracy']['total']}"
                 f"  parsed {count['parse_rate']['pass']}/{count['parse_rate']['total']}")
    cost = aggregate["cost"]["per_episode"]
    lines.append(f"cost per episode      main calls {cost['main_model_calls']:.1f}  sub calls {cost['sub_model_calls']:.1f}  "
                 f"executions {cost['executions']:.1f}  tokens {cost['total_tokens']:.0f}  "
                 f"model seconds {cost['model_duration_ms'] / 1000:.0f}")
    if result.get("judge"):
        quality = aggregate["judge_quality"]
        lines.append("judge agreement      " + "  ".join(
            f"{name}:" + ",".join(f"{field}={counts['agree']}/{counts['agree'] + counts['disagree']}"
                                   for field, counts in spec["fields"].items())
            for name, spec in quality.items()) + f"  invalid outputs {sum(spec['invalid'] for spec in quality.values())}")
        lines.append(f"judge calls          {result['judge']['calls']} for {result['judge']['views']} distinct views")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from ..cli import _load_dotenv
    from ..model import Model

    parser = argparse.ArgumentParser(prog="ama process-eval", description=__doc__)
    parser.add_argument("run_dir", nargs="+", type=Path)
    parser.add_argument("--dataset", type=Path, required=True, help="dataset with targets, used to score answers")
    parser.add_argument("--model", help="alias of the judge model; without it only program checks run")
    parser.add_argument("--config", type=Path, default=Path("ama.json"))
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--out", type=Path, help="write the full record here")
    args = parser.parse_args(argv)
    try:
        _load_dotenv()
        model = Model.from_config(args.model, args.config, timeout=args.timeout) if args.model else None
        with tempfile.TemporaryDirectory(prefix="ama-process-eval-") as work:
            result = evaluate(args.run_dir, args.dataset, model, Path(work))
        if args.out:
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, ImportError) as exc:
        print(f"ERROR: {exc}")
        return 1
    print(summary(result))
    if args.out:
        print(f"records: {args.out}")
    return 0
