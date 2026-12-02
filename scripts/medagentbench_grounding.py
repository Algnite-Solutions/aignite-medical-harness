"""Serial MedAgentBench acceptance driver. It uses the normal AMA resolver and scorer."""

from collections import Counter, defaultdict
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess

from ama.cli import _load_dotenv
from ama.data import load_dataset
from ama.evidence.lookup import Resolver
from ama.importers.medagentbench import SMOKE_IDS
from ama.model import Model
from ama.recorder import write_json
from ama.runner import execute


COVERAGE_TASK_COUNTS = {f"task{number}": 2 for number in range(1, 11)}
TERMINAL_DECISIONS = {
    "completed", "api_error", "call_limit", "interrupted", "error", "invalid_decision",
    "case_deadline", "ambiguous_tool_timeout",
}


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def coverage_ids(test_ids):
    counts = Counter()
    selected = []
    for episode in test_ids:
        task = episode.partition("_")[0]
        if episode not in SMOKE_IDS and counts[task] < 2:
            selected.append(episode)
            counts[task] += 1
    if counts != COVERAGE_TASK_COUNTS or len(set(selected)) != 20:
        raise ValueError("coverage requires two distinct non-smoke episodes per task type")
    return selected


def lock_inputs(dataset, alias):
    config = Path(os.environ.get("CONFIG", "ama.json")).resolve()
    research = Path(os.environ["GROUNDING_RESEARCH_CONFIG"]).resolve()
    instructions = Path(os.environ["GROUNDING_INSTRUCTIONS"]).resolve()
    sources = sorted(Path("src/ama").rglob("*.py"))
    sources += [Path("scripts/run_medagentbench.sh"), Path(__file__)]
    return {
        "dataset": str(dataset),
        "input_sha256": {file: digest(dataset / file) for file in
                         ("dataset.json", "episodes.jsonl", "instructions.txt", "patients.jsonl", "cases.jsonl")},
        "model": alias,
        "max_calls": int(os.environ.get("MAX_CALLS", "12")),
        "timeout": float(os.environ.get("TIMEOUT", "120")),
        "config": str(config), "config_sha256": digest(config),
        "research": str(research), "research_sha256": digest(research),
        "instructions": str(instructions), "instructions_sha256": digest(instructions),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {path.resolve().relative_to(Path.cwd()).as_posix(): digest(path) for path in sources},
    }


def _decision_rows(run):
    decisions = defaultdict(list)
    for line in (run / "decisions.jsonl").read_bytes().splitlines():
        if line.strip():
            row = json.loads(line)
            decisions[row["episode_id"], row["turn_id"]].append(row)
    return decisions


def _execution_status(episode, expected_turns, decisions):
    if episode not in expected_turns:
        return "episode_missing_from_run", None
    turns = expected_turns[episode]
    if len(turns) != 1:
        return "invalid_expected_turns", None
    rows = decisions.get((episode, turns[0]), [])
    if len(rows) != 1:
        return ("duplicate_decisions" if rows else "missing_decision"), None
    row = rows[0]
    state = row.get("termination")
    calls = row.get("model_calls")
    if state == "not_executed":
        return "not_executed", state
    if not isinstance(state, str) or state not in TERMINAL_DECISIONS:
        return "missing_terminal_state", state
    if type(calls) is not int or calls < 1:
        return "no_recorded_model_call", state
    return None, state


def audit(run, expected, evaluate):
    resolver = Resolver(run)
    manifest = json.loads((run / "manifest.json").read_bytes())
    expected_turns = {episode: turns for episode, turns in manifest.get("expected_turns", {}).items()
                      if episode in resolver.episodes}
    try:
        decisions = _decision_rows(run)
    except (ValueError, OSError, KeyError, TypeError):
        decisions = None
    score = evaluate(run) if decisions is not None else None
    rows = []
    for episode in expected:
        gap, termination = (_execution_status(episode, expected_turns, decisions)
                            if decisions is not None else ("decisions_unavailable", None))
        claims = (resolver.claims(episode) if episode in resolver.episodes
                  else {"status": "episode_missing_from_run", "claims": []})
        final = [claim for claim in claims["claims"]
                 if claim["agent_id"] == "parent" and claim["stage"] == "final"]
        complete = False
        references = []
        for claim in final:
            lookup = resolver.lookup(episode, claim["claim_id"])
            for ref in lookup["references"]:
                source = ref["source"]
                handoff = ref["handoff"]["status"]
                derivation = source.get("derivation", {}).get("status")
                references.append({"claim_id": claim["claim_id"], "evidence_id": ref["evidence_id"],
                                   "visibility": ref["visibility"], "handoff": handoff,
                                   "source": source["status"], "derivation": derivation})
                complete |= (handoff == "handoff" and ref["visibility"] == "visible"
                             and source["status"] == "resolved" and derivation == "verified")
        rows.append({"episode_id": episode, "task": episode.partition("_")[0],
                     "complete": complete and gap is None, "references": references,
                     "termination": termination, "execution_gap": gap, "grounding_status": claims["status"]})
    counts = {}
    for task in sorted({row["task"] for row in rows}):
        group = [row for row in rows if row["task"] == task]
        counts[task] = {"complete": sum(row["complete"] for row in group), "total": len(group)}
    return {"run": str(run), "task_counts": counts, "episodes": rows,
            "complete": sum(row["complete"] for row in rows), "total": len(rows),
            "execution_gaps": [{"episode_id": row["episode_id"], "reason": row["execution_gap"]}
                               for row in rows if row["execution_gap"]],
            "task_score": score["aggregate"] if score else None,
            "termination_counts": score["termination_counts"] if score else None}


def main(command, args, dataset_path, check_run_inputs, evaluate):
    if len(args) != 1:
        raise ValueError(f"{command} expects one model alias or cohort")
    output = Path(os.environ["GROUNDING_BATCH_DIR"]).expanduser().resolve()
    lock_path = output / "acceptance-lock.json"
    if command == "grounding-prepare":
        folder = dataset_path()
        check_run_inputs(folder)
        ds = load_dataset(folder, with_targets=False)
        lock = {"inputs": lock_inputs(folder, args[0]),
                "smoke": list(SMOKE_IDS), "coverage": coverage_ids(ds.info.splits["test"])}
        output.mkdir(parents=True, mode=0o700, exist_ok=False)
        write_json(lock_path, lock)
        print(f"Locked {len(lock['smoke'])} smoke and {len(lock['coverage'])} coverage tasks: {lock_path}")
        return 0
    if args[0] not in {"smoke", "coverage"}:
        raise ValueError("cohort must be smoke or coverage")
    group = args[0]
    lock = json.loads(lock_path.read_bytes())
    group_root = output / group
    run_link = group_root / "run.json"
    if command == "grounding-audit":
        run = Path(json.loads(run_link.read_bytes())["run"])
        expected = lock[group]
        if group == "coverage" and coverage_ids(expected) != expected:
            raise ValueError("invalid locked coverage cohort")
        result = audit(run, expected, evaluate)
        if group == "coverage":
            result["coverage_passed"] = (not result["execution_gaps"]
                                         and all(row["complete"] for row in result["task_counts"].values()))
        write_json(group_root / "grounding-summary.json", result)
        print(f"Complete chains: {result['complete']}/{result['total']}")
        print(f"Execution gaps: {len(result['execution_gaps'])}/{result['total']}")
        return int(group == "coverage" and not result["coverage_passed"])
    folder = Path(lock["inputs"]["dataset"])
    initial = lock["inputs"]
    if lock_inputs(folder, initial["model"]) != initial:
        raise ValueError("runtime or input differs from the acceptance lock")
    _load_dotenv()
    model = Model.from_config(initial["model"], initial["config"], timeout=initial["timeout"])
    group_root.mkdir(mode=0o700, exist_ok=False)
    path = execute(folder, model, episode_ids=lock[group], runs_root=group_root / "runs",
                   instruction_file=initial["instructions"], max_calls=initial["max_calls"],
                   tools_path=Path("src/ama/importers/medagentbench.py"),
                   research_config=initial["research"], grounding=True)
    write_json(run_link, {"run": str(path)})
    return int(json.loads((path / "manifest.json").read_bytes())["termination"] != "completed")
