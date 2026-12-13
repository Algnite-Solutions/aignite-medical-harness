import json

import pytest

from ama.importers.mimic_cdm import import_mimic_cdm
from scripts.mimic_cdm_batch import PacedModel, merge_batch, run_batch
from ama.model import Model, ModelError
from ama.runner import execute
from tests.support.fakes import FakeModel
from tests.support.mimic_cdm import _source


def test_batch_merge_preserves_one_case_transcripts_and_scores(tmp_path):
    out = tmp_path / "mimic_cdm"
    import_mimic_cdm(_source(tmp_path / "source"), out)
    folder = out / "classification"
    shards = {}
    for case_id, diagnosis in (("1", "appendicitis"), ("2", "cholecystitis")):
        model = FakeModel(json.dumps({"turn_id": "t1", "answer": diagnosis,
                                      "citations": ["hpi"], "reasoning_summary": "Supported by HPI."}))
        run = execute(folder, model, episode_ids=[case_id], runs_root=tmp_path / "shards")
        shards[case_id] = str(run)
    merged = merge_batch(tmp_path, {"episode_ids": ["1", "2"], "runs": shards})
    assert set(json.loads((merged / "messages.json").read_text())) == {"1", "2"}
    assert len((merged / "decisions.jsonl").read_text().splitlines()) == 2
    report = json.loads(next((merged / "evaluations").glob("*/metrics.json")).read_text())
    assert report["dimensions"]["answer"]["aggregate"]["classification"]["accuracy"]["num"] == 2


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


@pytest.mark.parametrize("standalone", [False, True])
def test_hundred_case_batch_merges_and_resumes_without_repeat_calls(tmp_path, monkeypatch, standalone):
    folder = tmp_path / "classification"
    folder.mkdir()
    ids = [str(index) for index in range(100 if standalone else 104)]
    splits = {"all": ids}
    if not standalone:
        splits["sample"] = ids[4:][::-1]
    (folder / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": folder.name, "splits": splits}))
    with (folder / "episodes.jsonl").open("w") as episodes, \
            (folder / "targets.jsonl").open("w") as targets:
        for case_id in ids:
            episodes.write(json.dumps({"id": case_id, "turns": [{"id": "t1", "evidence": [
                {"id": "hpi", "text": "RLQ pain"}]}]}) + "\n")
            targets.write(json.dumps({"id": case_id, "turns": {"t1": {
                "answer": "appendicitis", "evaluator": "classification", "labels": ["appendicitis", "other"]}}}) + "\n")
    (folder / "instructions.txt").write_text("Give a diagnosis.")
    (folder / "eval.json").write_text('{"answer": {"enabled": true}}')
    answer = json.dumps({"turn_id": "t1", "answer": "appendicitis",
                         "citations": ["hpi"], "reasoning_summary": "RLQ pain supports this."})
    model = FakeModel(*([answer] * 100))
    model.name = "fixture"
    model.timeout = 120
    monkeypatch.setattr(PacedModel, "from_config", lambda *args, **kwargs: model)
    out = tmp_path / "batch"
    merged = run_batch(folder, "fixture", out, delay=0)
    expected = ids if standalone else splits["sample"]
    assert json.loads((merged / "manifest.json").read_text())["episode_ids"] == expected
    report = json.loads(next((merged / "evaluations").glob("*/metrics.json")).read_text())
    assert report["dimensions"]["answer"]["aggregate"]["classification"]["accuracy"]["num"] == 100
    assert len(model.requests) == 100
    assert run_batch(folder, "fixture", out, delay=0) == merged
    assert len(model.requests) == 100
    assert len(json.loads((merged / "messages.json").read_text())) == 100
