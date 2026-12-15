"""Offline demonstration with the real CDM builder, tool adapter and CLI."""
import json
import shutil
from pathlib import Path

import pytest

from ama.cli import main
from ama.data import validate_dataset
from ama.importers.mimic_cdm import PATHOLOGIES
from ama.model import Model
from ama.runner import execute
from ama.trajectory import TrajectoryReader
from tests.support.data import rows
from tests.support.fakes import FakeModel, call, calls, decision
from tests.support.mimic_cdm import _source

TOOLS = Path("src/ama/importers/mimic_cdm_tools.py")


@pytest.fixture
def paired(tmp_path):
    # The cross-mode rejection test intentionally replaces one answer key.
    folder = shutil.copytree("datasets/mimic_cdm_demo", tmp_path / "paired")
    return folder / "classification", folder / "open_qa"


def test_static_demo_matches_the_paired_importer(tmp_path, paired):
    output = tmp_path / "processed" / "ama_benchmark" / "mimic_cdm"
    assert main(["import", "mimic-cdm", "--source", str(_source(tmp_path / "synthetic")),
                 "--out", str(output)]) == 0
    assert {p.name for p in output.iterdir()} == {"classification", "open_qa", "benchmark.json"}
    for demo in paired:
        actual = output / demo.name
        assert not validate_dataset(actual)
        for name in ("instructions.txt", "tool_data_files.json", "eval.json"):
            assert (actual / name).read_bytes() == (demo / name).read_bytes()
        assert {p.name for p in actual.glob("eval*.json")} == {"eval.json"}
        demo_targets = {r["id"]: r["turns"] for r in rows(demo, "targets.jsonl")}
        for record in rows(actual, "targets.jsonl"):
            assert record["turns"] == demo_targets[record["id"]]


def test_paired_tasks_have_identical_tools_and_different_prompts(paired):
    closed, free = paired
    for filename in ("episodes.jsonl", "cases.jsonl", "lab_mapping.json", "tool_data_files.json"):
        assert (closed / filename).read_bytes() == (free / filename).read_bytes()
    for task in paired:
        assert validate_dataset(task) == []
        prompt = (task / "instructions.txt").read_text()
        assert all((label in prompt) == (task == closed) for label in PATHOLOGIES)
        targets = [r["turns"]["t1"] for r in rows(task, "targets.jsonl")]
        assert sorted(t.get("coarse", t)["answer"] for t in targets) == sorted(PATHOLOGIES)
        assert all(t["evaluator"] == task.name for t in targets)
        assert all(t.get("labels") == (list(PATHOLOGIES) if task == closed else None) for t in targets)
    assert "judge_model" not in (closed / "eval.json").read_text()
    assert json.loads((free / "eval.json").read_text())["answer"] == {
        "enabled": True, "judge_model": "dgx-qwen36-judge"}


def test_cli_sample_runs_both_tasks_in_the_locked_order(tmp_path, monkeypatch):
    from tests.support.dataset_contracts import mimic_cdm

    source, lock, _ = mimic_cdm(tmp_path, monkeypatch)
    ids = json.loads(lock.read_text())["sample"]["episode_ids"]
    for mode in ("classification", "open_qa"):
        runs = tmp_path / "runs" / mode
        agent = FakeModel(*(decision("t1", "appendicitis") for _ in ids))
        monkeypatch.setattr(Model, "from_config", lambda *args, **kwargs: agent)
        assert main(["run", str(source.parent / mode), "--split", "sample", "--model", "fake",
                     "--tools", str(TOOLS), "--runs-root", str(runs)]) == 0
        manifest, = runs.glob("*/manifest.json")
        assert json.loads(manifest.read_text())["episode_ids"] == ids
        assert len(agent.requests) == 100


def test_run_both_modes_and_evaluate_without_replaying_the_agent(tmp_path, paired, monkeypatch):
    closed, free = paired
    agents = [FakeModel(calls(call("physical_examination", "{}")), decision("t1", answer))
              for answer in ("Appendicitis", "Acute appendicitis")]
    runs = []
    with monkeypatch.context() as guard:
        original = Path.open

        def visible_only(path, *args, **kwargs):
            assert path.name not in {"targets.jsonl", "eval.json", "grading_prompts.yaml"}
            return original(path, *args, **kwargs)

        guard.setattr(Path, "open", visible_only)
        for task, agent in zip(paired, agents):
            run = execute(task, agent, tools_path=TOOLS, episode_ids=["1"], runs_root=tmp_path / "runs")
            runs.append(run)
            trace, = TrajectoryReader(run).read()
            assert len(trace.turns) == 2 and trace.turns[0].tool_call_ids == ["call-1"]
            assert any(e["kind"] == "tool_call" and e["status"] == "ok" for e in trace.events)
            history, tools = agent.requests[1]
            assert all((label in json.dumps(history)) == (task == closed) for label in PATHOLOGIES)
            assert tools and "Tenderness" in history[-1]["content"]
    assert runs[0] != runs[1]
    judge = FakeModel('{"verdict":"correct"}', '{"verdict":"correct"}')
    loaded = []

    def load_judge(alias, *args, **kwargs):
        loaded.append(alias)
        return judge

    monkeypatch.setattr(Model, "from_config", load_judge)
    with monkeypatch.context() as guard:
        guard.setattr("ama.evaluation.llm_judge.grading_prompt", lambda _: pytest.fail("unexpected prompt"))
        assert main(["eval", str(runs[0]), "--dimension", "answer"]) == 0
    assert not loaded and not judge.requests
    assert main(["eval", str(runs[1]), "--dimension", "answer"]) == 0
    override = tmp_path / "medval.json"
    override.write_text('{"answer":{"enabled":true,"judge_model":"dgx-medval-4b"}}')
    assert main(["eval", str(runs[1]), "--eval-config", str(override)]) == 0
    assert judge.requests[0] == judge.requests[1]
    assert len(judge.requests) == 2 and all(len(a.requests) == 2 for a in agents)
    assert loaded == ["dgx-qwen36-judge", "dgx-medval-4b"]
    for task, run in zip(paired, runs):
        for folder in (run / "evaluations").iterdir():
            result, = rows(folder, "results.jsonl")
            assert result["evaluator"] == task.name and result["score"] == 1
            assert result["turn_index"] == 1
    # Even when episode/turn IDs match, the opposite answer key is incompatible.
    (free / "targets.jsonl").write_bytes((closed / "targets.jsonl").read_bytes())
    assert main(["eval", str(runs[1])]) == 1
    assert len(list((runs[1] / "evaluations").iterdir())) == 2


def test_primary_diagnosis_reaches_only_the_judge(tmp_path):
    from ama.evaluation import EvaluationConfig, evaluate_run
    from ama.importers.mimic_cdm import import_mimic_cdm

    folder = tmp_path / "paired"
    import_mimic_cdm(_source(tmp_path / "source"), folder)
    closed, free = folder / "classification", folder / "open_qa"
    assert rows(closed, "targets.jsonl")[0]["turns"]["t1"]["answer"] == "appendicitis"
    target = rows(free, "targets.jsonl")[0]["turns"]["t1"]
    assert target["coarse"]["answer"] == "appendicitis"
    assert "anemia" in target["source_reference"] and not target["review_flags"]
    for name in ("cases.jsonl", "lab_mapping.json", "instructions.txt", "episodes.jsonl", "dataset.json"):
        assert "perforation" not in (free / name).read_text()
        assert "anemia" not in (free / name).read_text()
    agent = FakeModel(calls(call("physical_examination", "{}")), decision("t1", "Appendicitis"))
    run = execute(free, agent, episode_ids=["1"], tools_path=TOOLS, runs_root=tmp_path / "runs")
    assert "perforation" not in json.dumps(agent.requests) and "anemia" not in json.dumps(agent.requests)
    judge = FakeModel('{"verdict":"partial"}')
    output = evaluate_run(run, EvaluationConfig(answer={"enabled": True, "judge_model": "test"}),
                          judge_models={"answer": judge})
    payload = json.loads(judge.requests[0][0][1]["content"])
    assert payload["reference_answer"] == "Acute appendicitis with perforation"
    assert json.loads(payload["candidate_answer"]) == {"diagnosis": "Appendicitis", "reasoning_summary": ""}
    assert "anemia" not in json.dumps(judge.requests)
    result, = rows(output, "results.jsonl")
    assert result["score"] == 0.5 and result["metrics"]["coarse_label_match"]
    assert result["metadata"]["native_verdict"] == "partial"
    metrics = json.loads((output / "metrics.json").read_text())["dimensions"]["answer"]["aggregate"]["open_qa"]
    assert metrics["strict_accuracy"]["value"] == 0
    assert metrics["coarse_label_accuracy"]["value"] == 1
