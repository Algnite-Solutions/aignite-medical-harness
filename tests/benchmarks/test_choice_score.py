"""Exercise the shared scorer through the ordinary saved-run entry point."""

import json

import pytest

from ama.cli import main
from ama.data import load_dataset
from ama.scorer import REGISTRY
from tests.support.data import write_dataset


@pytest.fixture
def choice_run(tmp_path):
    source = tmp_path / "dataset"
    source.mkdir()
    episode_ids = ["object", "bare", "wrong", "prose", "failed", "missing"]
    episodes = [{"id": eid, "turns": [{"id": "t1", "evidence": []}]} for eid in episode_ids]
    targets = [{"id": eid, "turns": {"t1": {"options": ["A", "B", "C"], "answer": {"choice": "A"}}}}
               for eid in episode_ids]
    write_dataset(source, episodes, targets)
    (source / "eval.json").write_text('{"scorer":"closed_qa_choice_v1"}')

    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "mode": "run", "run_id": "synthetic", "model": "fixture", "dataset_dir": str(source),
        "episode_ids": episode_ids, "expected_turns": {eid: ["t1"] for eid in episode_ids},
        "output_contract_version": 3,
    }))
    rows = [{"episode_id": eid, "turn_id": "t1", "decision": {"answer": answer},
             "termination": "api_error" if eid == "failed" else "completed",
             "output_validation": {"strict_compliance": eid == "object"}}
            for eid, answer in zip(episode_ids, ({"choice": "A"}, "A", "B", "The answer is A", "A"))]
    (run / "decisions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return source, run, rows


def test_shared_choice_scorer_works_through_standard_eval(choice_run):
    _, run, _ = choice_run
    assert main(["eval", str(run)]) == 0
    result = json.loads((run / "metrics.json").read_text())
    assert result["scorer"] == "closed_qa_choice_v1"
    scored = result["scored"]
    totals = scored["aggregate"]
    assert totals["accuracy"] == {"num": 2, "den": 6, "value": 2 / 6}
    assert totals["valid_answer_rate"]["num"] == 3
    assert totals["execution_failure_count"] == 2
    assert totals["output_quality"]["strict_output_compliance"]["num"] == 1
    assert scored["per_episode"]["missing"]["turns"][0]["termination"] == "not_executed"


@pytest.mark.parametrize("case", ["duplicate", "unknown_episode", "unknown_turn"])
def test_shared_choice_scorer_rejects_ambiguous_submissions(choice_run, case):
    source, _, rows = choice_run
    row = rows[0]
    decisions = {
        "duplicate": {"object": [row, row]},
        "unknown_episode": {"unknown": [row]},
        "unknown_turn": {"object": [{**row, "turn_id": "other"}]},
    }[case]
    with pytest.raises(ValueError, match="unknown"):
        REGISTRY["closed_qa_choice_v1"](load_dataset(source, with_targets=True), decisions)
