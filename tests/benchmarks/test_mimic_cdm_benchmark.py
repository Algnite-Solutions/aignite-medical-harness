"""MIMIC-CDM benchmark construction, scoring and paired comparisons."""

import json
from ast import literal_eval
from pathlib import Path

import pytest

from ama.cli import _eval_run, main as ama_main
from ama.data import load_dataset, validate_dataset
from ama.importers.mimic_cdm import PATHOLOGIES, import_mimic_cdm
from ama.importers.mimic_cdm_benchmark import _select_ids, build_benchmark
from ama.model import Model, ModelError
from ama.runner import execute
from ama.scorer import REGISTRY
from scripts.mimic_cdm_batch import PacedModel, merge_batch, run_batch
from scripts.mimic_cdm_compare import compare_runs, main as compare_main
from tests.support.fakes import FakeModel, call, calls
from tests.support.mimic_cdm import _source


@pytest.fixture
def benchmark_dir(tmp_path: Path) -> Path:
    processed = tmp_path / "processed"
    import_mimic_cdm(_source(tmp_path / "source"), processed)
    out = tmp_path / "benchmark"
    build_benchmark(processed / "mimic_cdm_full_info",
                    processed / "mimic_cdm_interactive", out, ids=["1", "2"])
    return out


def test_paired_views_have_same_task_targets_and_hpi(tmp_path):
    processed = tmp_path / "processed"
    import_mimic_cdm(_source(tmp_path / "source"), processed)
    out = tmp_path / "benchmark"
    build_benchmark(processed / "mimic_cdm_full_info",
                    processed / "mimic_cdm_interactive", out, ids=["2", "1"])
    variants = [out / f"mimic_cdm_open_{name}" for name in ("hpi", "interactive", "full_info")]
    datasets = [load_dataset(folder, with_targets=True) for folder in variants]
    assert all(validate_dataset(folder) == [] for folder in variants)
    assert all(ds.info.splits["all"] == ["2", "1"] for ds in datasets)
    assert all(ds.targets == datasets[0].targets for ds in datasets)
    assert [ep.turns[0].evidence[0] for ep in datasets[0].episodes] == [
        ep.turns[0].evidence[0] for ep in datasets[1].episodes]
    assert len(datasets[0].episodes[0].turns[0].evidence) == 1
    assert len(datasets[2].episodes[0].turns[0].evidence) > 1
    assert all(all(label not in (folder / "instructions.txt").read_text() for label in PATHOLOGIES)
               for folder in variants)
    assert len({(folder / "instructions.txt").read_text().split("\n")[0]
                for folder in variants}) == 1
    assert all(ds.eval_config.scorer == "mimic_cdm_open" for ds in datasets)
    assert all("answer.diagnosis" in (folder / "instructions.txt").read_text() for folder in variants)


def test_free_diagnosis_synonyms_and_ambiguous_predictions(benchmark_dir):
    dataset = load_dataset(benchmark_dir / "mimic_cdm_open_full_info", with_targets=True)
    decisions = {
        "1": [{"turn_id": "t1", "decision": {"answer": {"diagnosis": "Acute appendiceal inflammation"}},
               "termination": "completed"}],
        "2": [{"turn_id": "t1", "decision": {"answer": {
            "diagnosis": "Could be cholecystitis or pancreatitis"}}, "termination": "completed"}],
    }
    report = REGISTRY["mimic_cdm_open"](dataset, decisions)
    assert report["aggregate"]["keyword_match"]["num"] == 1
    assert report["aggregate"]["valid_answer_rate"]["num"] == 2
    assert report["per_episode"]["2"]["turns"][0]["metadata"]["keyword_match"]["status"] == "ambiguous"


def test_mismatched_source_variant_fails_before_writing(tmp_path):
    processed = tmp_path / "processed"
    import_mimic_cdm(_source(tmp_path / "source"), processed)
    tool_dir = processed / "mimic_cdm_interactive"
    cases_path = tool_dir / "cases.jsonl"
    cases = [json.loads(line) for line in cases_path.read_text().splitlines()]
    cases[0]["hpi"] = "different admission"
    cases_path.write_text("\n".join(json.dumps(case) for case in cases) + "\n")
    out = tmp_path / "benchmark"
    with pytest.raises(ValueError, match="HPI mismatch"):
        build_benchmark(processed / "mimic_cdm_full_info", tool_dir, out, ids=["1"])
    assert not out.exists()


def test_balanced_holdout_selection_excludes_pilot():
    labels = ("appendicitis", "cholecystitis", "diverticulitis", "pancreatitis")
    targets = [{"id": f"{label}-{index}", "turns": {"t1": {"answer": {"diagnosis": label}}}}
               for label in labels for index in range(3)]
    pilot = _select_ids(targets, None, 1, 42, set())
    holdout = _select_ids(targets, None, 1, 43, set(pilot))
    assert len(pilot) == len(holdout) == 4
    assert not set(pilot) & set(holdout)
    assert _select_ids(targets, None, 1, 42, set()) == pilot


def _diagnosis_reply(diagnosis: str) -> str:
    return json.dumps({"turn_id": "t1", "answer": {"diagnosis": diagnosis}, "citations": ["hpi"],
                       "reasoning_summary": "The available findings support this diagnosis."})


@pytest.fixture
def paired_runs(tmp_path: Path, benchmark_dir: Path) -> dict[str, dict[str, Path]]:
    matrix = {}
    for model_name in ("model-a", "model-b"):
        matrix[model_name] = {}
        for variant in ("hpi", "interactive", "full_info"):
            second = ("pancreatitis" if (model_name, variant) in {
                ("model-a", "hpi"), ("model-b", "interactive")} else "cholecystitis")
            messages = [_diagnosis_reply("appendicitis"), _diagnosis_reply(second)]
            if model_name == "model-a" and variant == "interactive":
                messages.insert(0, calls(call("physical_examination", "{}")))
            model = FakeModel(*messages)
            model.name = model_name
            model.config = {"model": model_name}
            folder = benchmark_dir / f"mimic_cdm_open_{variant}"
            # This matrix exercises the frozen V2 comparison protocol.
            run = execute(folder, model, runs_root=tmp_path / "runs", output_contract_version=2,
                          tools_path="src/ama/importers/mimic_cdm_tools.py"
                          if variant == "interactive" else None)
            assert _eval_run(run) == 0
            matrix[model_name][variant] = run
    return matrix


def test_comparison_preserves_medval_and_keyword_scores(paired_runs, monkeypatch):
    run = paired_runs["model-a"]["hpi"]
    judge = FakeModel('{"risk_level": 3, "error_type": "diagnosis", "reason": "different disease"}')
    monkeypatch.setattr(Model, "from_config", lambda *args, **kwargs: judge)
    assert ama_main(["eval", str(run), "--judge-model", "fake", "--judge-mode", "medval_risk"]) == 0
    report = compare_runs(paired_runs)
    result = report["results"]["model-a"]["hpi"]
    assert result["keyword_match"]["value"] == 0.5
    assert result["llm_judge"]["value"] == (1 + 0.25) / 2
    assert result["llm_judge_parse_rate"]["den"] == len(judge.requests) == 1
    assert report["paired"]["model-a"]["interactive_vs_hpi"]["left_only"] == 1


def test_paired_comparison_separates_model_and_tool_effects(paired_runs):
    matrix = paired_runs
    report = compare_runs(matrix)
    assert report["paired"]["model-a"]["interactive_vs_hpi"]["left_only"] == 1
    assert report["paired"]["model-b"]["interactive_vs_hpi"]["right_only"] == 1
    assert report["paired"]["models_on_full_info"]["both_correct"] == 2
    assert report["results"]["model-a"]["interactive"]["tool_calls"] == 1
    history_file = matrix["model-a"]["hpi"] / "messages.json"
    histories = json.loads(history_file.read_text())
    histories["1"][0]["content"] = "A different diagnosis task"
    history_file.write_text(json.dumps(histories))
    with pytest.raises(ValueError, match="actual system prompt"):
        compare_runs(matrix)


def test_default_judge_reads_free_diagnosis(benchmark_dir, tmp_path, monkeypatch):
    model = FakeModel(_diagnosis_reply("appendicitis"), _diagnosis_reply("pancreatitis"))
    run = execute(benchmark_dir / "mimic_cdm_open_hpi", model, runs_root=tmp_path / "runs",
                  output_contract_version=2)
    judge = FakeModel('{"verdict": "incorrect"}')
    monkeypatch.setattr(Model, "from_config", lambda *args, **kwargs: judge)

    assert ama_main(["eval", str(run), "--judge-model", "fake-judge"]) == 0
    scored = json.loads((run / "metrics.json").read_text())["scored"]
    assert scored["scorer"] == "mimic_cdm_open"
    assert scored["aggregate"]["keyword_match"]["value"] == 0.5
    assert scored["aggregate"]["llm_judge"]["value"] == 0.5
    assert len(judge.requests) == 1
    history, _ = judge.requests[0]
    assert "Candidate answer: pancreatitis" in history[-1]["content"]
    assert "Reference answer: cholecystitis" in history[-1]["content"]


def test_compare_cli_prints_and_saves_keyword_match(paired_runs, tmp_path, capsys):
    output = tmp_path / "comparison.json"
    args = ["--out", str(output)]
    for model, runs in paired_runs.items():
        args.extend(["--model", model, str(runs["hpi"]), str(runs["interactive"]), str(runs["full_info"])])

    assert compare_main(args) == 0
    results = json.loads(output.read_text())["results"]
    assert results["model-a"]["hpi"]["keyword_match"] == {"num": 1, "den": 2, "value": 0.5}
    assert results["model-b"]["full_info"]["keyword_match"]["value"] == 1.0
    lines = capsys.readouterr().out.splitlines()
    printed = dict(line.split(maxsplit=1) for line in lines if line.startswith("model-"))
    assert literal_eval(printed["model-a"]) == {"hpi": 0.5, "interactive": 1.0, "full_info": 1.0}
    assert literal_eval(printed["model-b"]) == {"hpi": 1.0, "interactive": 0.5, "full_info": 1.0}


def test_batch_merge_preserves_one_case_transcripts_and_scores(tmp_path, benchmark_dir):
    folder = benchmark_dir / "mimic_cdm_open_hpi"
    shards = {}
    for case_id, diagnosis in (("1", "appendicitis"), ("2", "cholecystitis")):
        model = FakeModel(json.dumps({"turn_id": "t1", "answer": diagnosis,
                                      "citations": ["hpi"], "reasoning_summary": "Supported by HPI."}))
        run = execute(folder, model, episode_ids=[case_id], runs_root=tmp_path / "shards")
        shards[case_id] = str(run)
    merged = merge_batch(tmp_path, {"episode_ids": ["1", "2"], "runs": shards})
    assert set(json.loads((merged / "messages.json").read_text())) == {"1", "2"}
    assert len((merged / "decisions.jsonl").read_text().splitlines()) == 2
    aggregate = json.loads((merged / "metrics.json").read_text())["scored"]["aggregate"]
    assert aggregate["keyword_match"]["num"] == 2
    assert aggregate["answer_object_format"]["num"] == 0


def test_paced_model_retries_only_rate_limits(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_BENCHMARK_KEY", "fixture")
    model = PacedModel("fixture", {"base_url": "https://example.invalid/v1",
                                   "model": "fixture", "api_key_env": "TEST_BENCHMARK_KEY"})
    model.request_delay = 0
    model.retry_log = tmp_path / "retries.jsonl"
    monkeypatch.setattr("scripts.mimic_cdm_batch.time.sleep", lambda _: None)
    attempts = []
    def complete(self, history, tools=None):
        attempts.append(1)
        if len(attempts) == 1:
            raise ModelError("HTTP 429", http_status=429)
        return {"role": "assistant", "content": "saved answer"}
    monkeypatch.setattr(Model, "complete", complete)
    assert model.complete([])["content"] == "saved answer"
    assert len(attempts) == 2
    assert json.loads(model.retry_log.read_text())["http_status"] == 429
    attempts.clear()
    def server_error(self, history, tools=None):
        attempts.append(1)
        if len(attempts) == 1:
            raise ModelError("HTTP 500", http_status=500)
        return {"role": "assistant", "content": "saved answer"}
    monkeypatch.setattr(Model, "complete", server_error)
    assert model.complete([])["content"] == "saved answer"
    assert len(attempts) == 2
    attempts.clear()
    def connection_error(self, history, tools=None):
        attempts.append(1)
        if len(attempts) == 1:
            raise ModelError("model connection failed: TimeoutError")
        return {"role": "assistant", "content": "saved answer"}
    monkeypatch.setattr(Model, "complete", connection_error)
    assert model.complete([])["content"] == "saved answer"
    assert len(attempts) == 2
    def bad_request(self, history, tools=None):
        attempts.append(1)
        raise ModelError("HTTP 400", http_status=400)
    monkeypatch.setattr(Model, "complete", bad_request)
    attempts.clear()
    with pytest.raises(ModelError):
        model.complete([])
    assert len(attempts) == 1


def test_hundred_case_batch_merges_and_resumes_without_repeat_calls(tmp_path, monkeypatch, capsys):
    folder = tmp_path / "mimic_cdm_open_hpi"
    folder.mkdir()
    ids = [str(index) for index in range(100)]
    (folder / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": folder.name, "splits": {"all": ids}}))
    with (folder / "episodes.jsonl").open("w") as episodes, \
            (folder / "targets.jsonl").open("w") as targets:
        for case_id in ids:
            episodes.write(json.dumps({"id": case_id, "turns": [{"id": "t1", "evidence": [
                {"id": "hpi", "text": "RLQ pain"}]}]}) + "\n")
            targets.write(json.dumps({"id": case_id, "turns": {"t1": {
                "answer": {"diagnosis": "appendicitis"}}}}) + "\n")
    (folder / "instructions.txt").write_text("Give a diagnosis.")
    (folder / "eval.json").write_text(json.dumps({"scorer": "mimic_cdm_open"}))
    answer = json.dumps({"turn_id": "t1", "answer": "appendicitis",
                         "citations": ["hpi"], "reasoning_summary": "RLQ pain supports this."})
    model = FakeModel(*([answer] * 100))
    model.name = "fixture"
    model.timeout = 120
    monkeypatch.setattr(PacedModel, "from_config", lambda *args, **kwargs: model)
    out = tmp_path / "batch"
    merged = run_batch(folder, "fixture", out, delay=0)
    assert json.loads((merged / "metrics.json").read_text())["scored"]["aggregate"][
        "keyword_match"]["num"] == 100
    assert len(model.requests) == 100
    assert run_batch(folder, "fixture", out, delay=0) == merged
    assert len(model.requests) == 100
    assert len(json.loads((merged / "messages.json").read_text())) == 100
