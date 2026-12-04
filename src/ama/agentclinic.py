"""Run an AgentClinic pilot through the normal AMA runner and a separate Moderator."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .data import load_dataset
from .importers.agentclinic import DEV_COUNT, EVAL_COUNT, MAX_CALLS, TURN, diagnosis_text, research_tool, role_model
from .model import Model, ModelError
from .recorder import write_json
from .runner import execute

TOOLS = Path(__file__).parent / "importers" / "agentclinic_tools.py"
NOTEBOOK_LIMIT = 1000
NOTEBOOK_PROMPT = (
    "Update the doctor's entire notebook for future, unrelated cases. Preserve useful earlier notes. "
    "Use the completed conversation, the doctor's diagnosis and the reference diagnosis to write general "
    "strategies for asking questions, ordering tests and weighing evidence. Omit specific patients, "
    "diseases and diagnoses. Return only the revised notebook, at most 1000 characters."
)
MODERATOR_PROMPT = (
    "Decide whether the doctor's diagnosis and the reference diagnosis identify the same disease. "
    "Allow equivalent terminology and standard abbreviations. If the doctor does not commit to the "
    "same diagnosis, answer No. Reply with only Yes or No."
)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _role_reply(model, prompt, payload):
    reply = model.complete([{"role": "system", "content": prompt},
                            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
    value = reply.get("content")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("model returned no text")
    return value.strip()


def _rows(run):
    rows = {}
    with (run / "decisions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            rows[row["episode_id"]] = row
    return rows


def _tool_diagnostics(run):
    with (run / "diagnostics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "tool_call":
                yield row


def _interactive_coverage(run, ids):
    messages = _json(run / "messages.json")
    evidence = {eid: {} for eid in ids}
    successful = {eid: {} for eid in ids}
    with (run / "diagnostics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            eid = event.get("episode_id")
            if eid not in evidence:
                continue
            if event["kind"] == "tool_call" and event["status"] == "ok":
                successful[eid][event["tool_call_id"]] = event["name"]
            if event["kind"] == "evidence_release" and event.get("source") == "tool":
                evidence[eid][event["tool_call_id"]] = event["name"]
    coverage = {}
    for eid in ids:
        history = messages.get(eid, [])
        assistant_indexes = [i for i, msg in enumerate(history) if msg["role"] == "assistant"]
        round_by_call = {call["id"]: turn for turn, i in enumerate(assistant_indexes[:-1])
                         for call in history[i].get("tool_calls") or []}
        consumed = {name for call, name in evidence[eid].items() if call in round_by_call}
        rounds = {round_by_call[call] for call in successful[eid] if call in round_by_call}
        asked = [round_by_call[call] for call, name in successful[eid].items()
                 if name == "ask_patient" and call in round_by_call]
        checked = [round_by_call[call] for call, name in successful[eid].items()
                   if name == "request_test" and call in round_by_call]
        coverage[eid] = {"successful_tools": sorted(set(successful[eid].values())),
                         "tool_evidence_seen": sorted(consumed), "tool_rounds": len(rounds),
                         "sequential_history_and_test": bool(asked and checked and min(asked) < max(checked))}
    return coverage


def _simulator_failures(run):
    failures = Counter()
    for event in _tool_diagnostics(run):
        error = event.get("error") or ""
        if event["status"] == "error" and (error.startswith("ModelError:") or error == "empty_simulator_response"):
            failures[event["episode_id"]] += 1
    return failures


def _technical_failure(termination, simulator_failures, verdict):
    return (termination not in {"completed", "invalid_decision", "call_limit", "output_limit"}
            or simulator_failures > 0 or verdict.startswith("moderator_error:"))


def _output_limits(run):
    last_response = {}
    with (run / "diagnostics.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event["kind"] == "model_call":
                last_response[event["episode_id"]] = event.get("response_metadata") or {}
    return {case_id for case_id, metadata in last_response.items()
            if metadata.get("finish_reason") == "length" and metadata.get("text_content_present") is False
            and metadata.get("tool_call_count") == 0}


def _termination(row, was_truncated):
    if was_truncated and row.get("error") == "final reply must contain text":
        return "output_limit"
    return row.get("termination", "not_executed")


def _observed_actions(messages):
    return [item["function"] for message in messages for item in (message.get("tool_calls") or [])]


def _reference(dataset, case_id):
    value = diagnosis_text(dataset.targets[case_id].turns[TURN])
    if not value:
        raise ValueError(f"missing reference diagnosis for {case_id}")
    return value


def _score(run, ids, directory, moderator):
    # The doctor run is already closed when references are loaded by the evaluator.
    truth = load_dataset(directory, with_targets=True)
    rows, messages = _rows(run), _json(run / "messages.json")
    simulator_failures = _simulator_failures(run)
    output_limits = _output_limits(run)
    cases = {}
    for case_id in ids:
        row = rows.get(case_id, {})
        diagnosis = diagnosis_text(row.get("decision"))
        termination = _termination(row, case_id in output_limits)
        correct, verdict = False, "no_diagnosis"
        if diagnosis:
            try:
                verdict = _role_reply(moderator, MODERATOR_PROMPT, {
                    "candidate": diagnosis, "reference": _reference(truth, case_id),
                }).casefold()
                if verdict not in {"yes", "no"}:
                    raise ValueError("Moderator must answer Yes or No")
                correct = verdict == "yes"
            except (ModelError, ValueError) as exc:
                correct, verdict = None, f"moderator_error:{type(exc).__name__}"
        cases[case_id] = {"diagnosis": diagnosis, "termination": termination,
                          "moderator": verdict, "correct": correct,
                          "technical_failure": _technical_failure(termination, simulator_failures[case_id], verdict),
                          "doctor_calls": row.get("model_calls", 0), "tool_failures": row.get("tool_failures", 0),
                          "simulator_failures": simulator_failures[case_id],
                          "actions": _observed_actions(messages.get(case_id, []))}
    correct = sum(row["correct"] is True for row in cases.values())
    failed = sum(row["technical_failure"] for row in cases.values())
    return {"run": str(run), "correct": correct, "total": len(ids), "technical_failures": failed,
            "accuracy": None if failed else correct / len(ids), "cases": cases}


def _instructions(directory, out, name, notebook, max_calls):
    base = (directory / "instructions.txt").read_text(encoding="utf-8")
    text = base + f"\nThe budget is {max_calls} doctor model calls total.\n"
    if name == "smoke":
        text += ("The smoke check verifies both functions. After the patient responds, call request_test "
                 "once before giving the final diagnosis.\n")
    if notebook:
        text += ("\nUse this notebook of general strategies as optional advice, never as patient evidence:\n"
                 f"<notebook>\n{notebook}\n</notebook>\n")
    path = out / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def _transcript(run, case_id):
    transcript = []
    for message in _json(run / "messages.json")[case_id]:
        if message["role"] != "system":
            entry = {key: message[key] for key in ("role", "content", "tool_call_id") if key in message}
            if message.get("tool_calls"):
                entry["tool_calls"] = _observed_actions([message])
            transcript.append(entry)
    return transcript


def _comparison(baseline, notebook):
    cases = []
    for case_id, first in baseline["cases"].items():
        second = notebook["cases"][case_id]
        if first["actions"] != second["actions"]:
            cases.append(case_id)
    return {"cases_with_different_tool_actions": cases, "trace_example": cases[0] if cases else None}


def _write_report(out, state):
    write_json(out / "report.json", state)
    toolbox = state.get("mode") == "toolbox"
    lines = ["# AgentClinic-MedQA pilot", "", f"Status **{state['status']}**", "",
             "| Arm | Correct | Assigned | Technical failures | Accuracy |" + (" Mechanism covered |" if toolbox else ""),
             "| --- | ---: | ---: | ---: | ---: |" + (" ---: |" if toolbox else "")]
    for name, arm in state["arms"].items():
        accuracy = "Unavailable" if arm["accuracy"] is None else f"{arm['accuracy']:.1%}"
        coverage = f" {arm['coverage']}/{arm['total']} |" if toolbox else ""
        lines.append(f"| {name} | {arm['correct']} | {arm['total']} | {arm['technical_failures']} | {accuracy} |" + coverage)
    if "comparison" in state:
        comparison = state["comparison"]
        example = comparison["trace_example"] or "none observed"
        lines.extend(["", f"Cases with different tool actions: {len(comparison['cases_with_different_tool_actions'])}.",
                      f"First trace to review: `{example}`. Each arm's run directory is in `report.json`."])
    for retry in state.get("retries", []):
        lines.extend(["", f"Retried `{retry['case_id']}` in the {retry['arm']} arm after a connection timeout. "
                      f"The archived retry ended as `{retry['retry_termination']}`."])
    if "error" in state:
        lines.extend(["", f"Run error: {state['error']}"])
    lines.extend(["", "Notebook feedback uses the development cases. The evaluation cases share a frozen notebook.",
                  "Pilot counts describe the selected cases and configuration."])
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _pilot_roster(directory):
    dataset = load_dataset(directory)
    imported = _json(directory / "import_report.json")
    dev = imported["development_ids"]
    evaluation = imported["pilot_ids"]
    ordered = [case.id for case in dataset.episodes]
    if (len(ordered) < DEV_COUNT + EVAL_COUNT or dev != ordered[:DEV_COUNT] or
            evaluation != ordered[DEV_COUNT:DEV_COUNT + EVAL_COUNT] or
            dev != dataset.info.splits.get("development") or evaluation != dataset.info.splits.get("pilot") or
            len(set(dev + evaluation)) != DEV_COUNT + EVAL_COUNT):
        raise ValueError("AgentClinic frozen roster does not match imported case order")
    return dataset, imported, dev, evaluation


def run_pilot(directory, out, *, doctor, simulator, moderator, smoke=False, max_calls=MAX_CALLS):
    directory, out = Path(directory).resolve(), Path(out).resolve()
    _, imported, dev, evaluation = _pilot_roster(directory)
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("max_calls must be positive")
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "source_sha256": imported["source_sha256"],
             "upstream_revision": imported["upstream_revision"], "smoke": smoke, "max_calls": max_calls,
             "doctor": doctor.name, "simulator": simulator.name, "moderator": moderator.name,
             "development_ids": dev[:1] if smoke else dev, "evaluation_ids": [] if smoke else evaluation,
             "notebook_protocol": "update on development only; freeze for evaluation", "development": [], "arms": {}}
    report = out / "report.json"
    write_json(report, state)
    binding = role_model.set(simulator)

    def run(name, ids, notebook=""):
        return execute(directory, doctor, episode_ids=ids, runs_root=out / name, tools_path=TOOLS,
                       max_calls=max_calls, instruction_file=_instructions(directory, out, name, notebook, max_calls))

    try:
        if smoke:
            path = run("smoke", dev[:1])
            state["arms"]["smoke"] = _score(path, dev[:1], directory, moderator)
            row = state["arms"]["smoke"]["cases"][dev[0]]
            successful = {event["name"] for event in _tool_diagnostics(path) if event["status"] == "ok"}
            covered = {"ask_patient", "request_test"} <= successful
            state["status"] = "completed" if covered and row["diagnosis"] and not row["technical_failure"] else "incomplete"
            return state

        notes = ""
        for index, case_id in enumerate(dev, 1):
            path = run(f"development-{index}", [case_id], notes)
            row = _rows(path)[case_id]
            termination = _termination(row, case_id in _output_limits(path))
            state["development"].append({"case_id": case_id, "run": str(path), "termination": termination})
            write_json(report, state)
            if _technical_failure(termination, _simulator_failures(path)[case_id], "no_diagnosis"):
                raise ValueError(f"technical failure in development case {case_id}; see its run artifacts")
            truth = load_dataset(directory, with_targets=True)
            notes = _role_reply(simulator, NOTEBOOK_PROMPT, {"notebook": notes,
                                "conversation": _transcript(path, case_id),
                                "doctor_diagnosis": diagnosis_text(row.get("decision")),
                                "reference_diagnosis": _reference(truth, case_id)})[:NOTEBOOK_LIMIT].rstrip()
            (out / f"notebook-{index}.txt").write_text(notes, encoding="utf-8")
        (out / "notebook-frozen.txt").write_text(notes, encoding="utf-8")
        for name, notebook in (("baseline", ""), ("notebook", notes)):
            path = run(name, evaluation, notebook)
            state["arms"][name] = _score(path, evaluation, directory, moderator)
            write_json(report, state)
        state["comparison"] = _comparison(state["arms"]["baseline"], state["arms"]["notebook"])
        state["status"] = "incomplete" if any(arm["technical_failures"] for arm in state["arms"].values()) else "completed"
        return state
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "incomplete",
                     error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        role_model.reset(binding)
        _write_report(out, state)


def _model(name, config, timeout):
    settings = _json(config)["models"].get(name, {})
    # The checked-in DGX endpoint is unauthenticated. Follow .env.example's
    # documented placeholder without changing the shared model registry.
    if name == "dgx-qwen36" and settings and "api_key_env" not in settings:
        os.environ.setdefault("DGX_API_KEY", "local-no-auth")
        return Model(name, {**settings, "api_key_env": "DGX_API_KEY"}, timeout)
    return Model.from_config(name, config, timeout=timeout)


def run_interactive_cases(directory, out, ids, *, doctor, simulator, moderator, verify_actions=False):
    """Run selected episodes without the MedQA-specific Notebook pilot protocol."""
    from .catalog import REGISTRY

    directory, out = Path(directory).resolve(), Path(out).resolve()
    dataset = load_dataset(directory)
    benchmark = dataset.info.name
    if benchmark not in REGISTRY or not benchmark.startswith("agentclinic-"):
        raise ValueError("expected an imported AgentClinic dataset")
    if not ids or len(ids) != len(set(ids)) or any(dataset.episode(eid) is None for eid in ids):
        raise ValueError("select existing AgentClinic episodes without duplicates")
    out.mkdir(parents=True, exist_ok=False)
    instruction_file = directory / "instructions.txt"
    if verify_actions:
        text = instruction_file.read_text(encoding="utf-8")
        text += ("\nUse at most one tool in each response and wait for its result before starting the next action. "
                 "First call ask_patient with a focused question. After reading the reply, call request_test "
                 "with a focused examination or test. An unavailable result may be followed by another focused request. "
                 "Cite evidence IDs returned by the tools.\n")
        if REGISTRY[benchmark].vision:
            text += "Call request_image once after request_test and before submitting the diagnosis.\n"
        instruction_file = out / "verification-instructions.txt"
        instruction_file.write_text(text, encoding="utf-8")
    binding = role_model.set(simulator)
    try:
        run = execute(directory, doctor, episode_ids=ids, runs_root=out / "runs", tools_path=TOOLS,
                      max_calls=MAX_CALLS, instruction_file=instruction_file)
    finally:
        role_model.reset(binding)
    arm = _score(run, ids, directory, moderator)
    coverage = _interactive_coverage(run, ids)
    for eid, row in arm["cases"].items():
        row.update(coverage[eid])
        row["required_tools_exercised"] = (row["sequential_history_and_test"] and
            (not REGISTRY[benchmark].vision or "request_image" in row["tool_evidence_seen"]))
    checked = all(row["required_tools_exercised"] and row["diagnosis"] for row in arm["cases"].values())
    status = "completed" if not arm["technical_failures"] and (checked or not verify_actions) else "incomplete"
    report = {"status": status, "benchmark": benchmark, "episodes": list(ids), "mode": "interactive",
              "doctor": doctor.name, "simulator": simulator.name, "moderator": moderator.name,
              "verify_actions": verify_actions, "result": arm}
    write_json(out / "report.json", report)
    return report


def main(argv=None):
    from .cli import _load_dotenv

    parser = argparse.ArgumentParser(prog="ama agentclinic", description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("ama.json"))
    parser.add_argument("--model", default="dgx-qwen36")
    parser.add_argument("--simulator-model", help="defaults to --model")
    parser.add_argument("--moderator-model", help="defaults to --model")
    parser.add_argument("--timeout", type=float, default=30)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--smoke", action="store_true", help="run and score one development case")
    modes.add_argument("--toolbox", action="store_true", help="verify all six Toolbox conditions on matched cases")
    modes.add_argument("--episode", action="append", help="run explicit cases from any AgentClinic variant; repeatable")
    parser.add_argument("--verify-actions", action="store_true", help="require native tools for the selected --episode cases")
    parser.add_argument("--book-corpus", type=Path, help="MedRAG textbook JSONL for --toolbox")
    parser.add_argument("--toolbox-cases", type=int, default=2, help="number of fixed pilot cases per Toolbox condition")
    parser.add_argument("--toolbox-autonomous-rag", action="store_true", help="allow doctors to decide whether to retrieve")
    args = parser.parse_args(argv)
    if bool(args.book_corpus) != args.toolbox:
        parser.error("--toolbox requires --book-corpus, which is only used by --toolbox")
    if args.toolbox_autonomous_rag and not args.toolbox:
        parser.error("--toolbox-autonomous-rag requires --toolbox")
    if args.verify_actions and not args.episode:
        parser.error("--verify-actions requires --episode")
    _load_dotenv()
    try:
        doctor, sim, judge = [_model(name, args.config, args.timeout) for name in
                              (args.model, args.simulator_model or args.model, args.moderator_model or args.model)]
        if args.toolbox:
            from .agentclinic_toolbox import run_toolbox
            result = run_toolbox(args.dataset, args.out, doctor=doctor, simulator=sim, moderator=judge,
                                 book_corpus=args.book_corpus, cases=args.toolbox_cases,
                                 require_retrieval=not args.toolbox_autonomous_rag)
        elif args.episode:
            result = run_interactive_cases(args.dataset, args.out, args.episode, doctor=doctor, simulator=sim,
                                           moderator=judge, verify_actions=args.verify_actions)
        else:
            result = run_pilot(args.dataset, args.out, doctor=doctor, simulator=sim, moderator=judge, smoke=args.smoke)
        print(f"{result['status']}: {args.out / 'report.json'}")
        return 0 if result["status"] == "completed" else 1
    except (ModelError, OSError, ValueError, KeyError) as exc:
        print(f"ERROR: {exc}")
        return 1
