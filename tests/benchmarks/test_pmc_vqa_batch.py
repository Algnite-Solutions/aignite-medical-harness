import io
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from ama.data import load_dataset
from ama.importers.pmc_vqa import import_pmc_vqa
from scripts.audit_pmc_vqa_runs import audit
from ama.model import Model
from scripts.pmc_vqa import evaluate, main, package_identity, read, tables
from scripts.pmc_vqa_batch import merge_campaign, run_batch
from tests.support.pmc_vqa import source_fixture


@pytest.fixture
def setup_batch(tmp_path, monkeypatch):
    raw, source = source_fixture(tmp_path, [{}] * 4)
    folder = tmp_path / "dataset"
    import_pmc_vqa(raw, folder, source_lock=source)
    indexed = tables(folder)
    ids = list(indexed["episodes.jsonl"])
    lock = {"count": len(ids), "episode_ids": ids, **package_identity(folder, indexed, ids)}
    config = tmp_path / "models.json"
    models = {"chat": {"model": "mock", "base_url": "https://test.invalid", "api_key_env": "MOCK_CREDENTIAL"}}
    models["responses"] = {**models["chat"], "api": "responses"}
    config.write_text(json.dumps({"models": models}))
    monkeypatch.setenv("MOCK_CREDENTIAL", "fixture")
    return folder, lock, tmp_path / "campaign", config


def fake_reply(request, timeout):
    answer = json.dumps({"answer": {"choice": "C"}, "citations": ["image"], "reasoning_summary": "Fixture."})
    payload = json.loads(request.data)
    if request.full_url.endswith("/responses"):
        assert "input" in payload and payload["store"] is False
        result = {"model": "mock-served", "status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": answer}]}]}
    else:
        assert request.full_url.endswith("/chat/completions") and "messages" in payload
        result = {"model": "mock-served", "choices": [{"message": {"role": "assistant", "content": answer}}]}
    return io.BytesIO(json.dumps(result).encode())


def test_batch_cli_stdout_is_json_on_fresh_requests(setup_batch, monkeypatch, capsys):
    folder, lock, campaign, config = setup_batch
    lock_path = folder.parent / "cohort.lock.json"
    lock_path.write_text(json.dumps(lock))
    monkeypatch.chdir(folder.parent)
    monkeypatch.setattr("sys.argv", ["pmc_vqa", "batch", "--dataset", str(folder),
                        "--lock", str(lock_path), "--campaign", str(campaign), "--config", str(config),
                        "--model", "chat", "--workers", "2", "--limit", "2"])
    calls = []
    def request(req, timeout):
        calls.append(req.full_url)
        return fake_reply(req, timeout)
    monkeypatch.setattr("urllib.request.urlopen", request)
    main()
    stdout, stderr = capsys.readouterr()
    report = json.load(io.StringIO(stdout))
    assert len(calls) == report["attempts_frozen"] == 2
    assert report["stop_http_status"] is None and report["remaining_in_prefix"] == 0
    assert stderr.count("records: ") == 2


@pytest.mark.parametrize("alias", ["responses", "chat"])
def test_native_transport_prefix_resume_and_offline_merge(setup_batch, monkeypatch, alias):
    folder, lock, campaign, config = setup_batch
    calls = []
    def request(req, timeout):
        calls.append(req.full_url)
        return fake_reply(req, timeout)
    monkeypatch.setattr("urllib.request.urlopen", request)
    args = folder, lock, campaign, alias, config
    assert run_batch(*args, limit=2)["attempts_frozen"] == 2
    assert run_batch(*args, limit=2)["attempts_frozen"] == 2 and len(calls) == 2
    with pytest.raises(ValueError, match="unsent episode"):
        merge_campaign(folder, lock, campaign)
    assert run_batch(*args, workers=3)["attempts_frozen"] == 4
    result = merge_campaign(folder, lock, campaign)
    assert result["metrics"]["accuracy"] == {"num": 4, "den": 4, "value": 1}
    assert evaluate(Path(result["run"]), lock) == result["metrics"]
    assert len(calls) == 4
    assert all(url.endswith("/responses" if alias == "responses" else "/chat/completions") for url in calls)
    with pytest.raises(ValueError, match="settings differ"):
        run_batch(*args, timeout=14)
    summary = audit(Path(result["run"]), load_dataset(folder, with_targets=True), lock)
    assert summary["returned_model_counts"] == {"mock-served": 4}
    assert summary["questions_by_attempt_count"] == {1: 4} and summary["verified_image_input_histories"] == 4
    relocated = folder.rename(folder.parent / "relocated")
    assert audit(Path(result["run"]), load_dataset(relocated, with_targets=True), lock) == summary


def test_429_pauses_only_unsent_items_and_crash_shards_stay_frozen(setup_batch, monkeypatch):
    folder, lock, campaign, config = setup_batch
    calls = []
    def request(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise HTTPError(req.full_url, 429, "mock throttle", {}, io.BytesIO(b""))
        return fake_reply(req, timeout)
    monkeypatch.setattr("urllib.request.urlopen", request)
    args = folder, lock, campaign, "responses", config
    first = run_batch(*args, workers=1)
    assert first["stop_http_status"] == 429 and first["remaining_in_prefix"] == 3
    run_batch(*args, workers=1)
    ids = lock["episode_ids"]
    shards = [next((campaign / "shards" / eid).iterdir()) for eid in ids]
    # Two crash windows after HTTP dispatch: a persisted assistant message, or an unknown outcome.
    for shard in shards[1:3]:
        (shard / "decisions.jsonl").write_text("")
    (shards[2] / "messages.json").write_text("{}")
    (shards[2] / "diagnostics.jsonl").write_text("")
    assert run_batch(*args)["attempts_frozen"] == 4 and len(calls) == 4
    result = merge_campaign(folder, lock, campaign)
    metrics = result["metrics"]
    assert metrics["accuracy"]["num"] == 2 and metrics["accuracy"]["den"] == 4
    assert metrics["execution_failure_count"] == 2
    sources = read(Path(result["run"]) / "sources.json")["episodes"]
    assert [sources[eid]["recovery"] for eid in ids] == ["none", "persisted_reply", "unknown_submission", "none"]
    assert not (shards[1] / "decisions.jsonl").read_bytes()
    summary = audit(Path(result["run"]), load_dataset(folder, with_targets=True), lock)
    assert summary["http_error_counts"] == {"429": 1}
    assert summary["execution_failure_reasons"] == {"http_429": 1, "intent_only_outcome_unknown": 1}
    assert summary["delivery_evidence"] == {"http_error_response": 1, "provider_response": 2, "unconfirmed": 1}
    assert summary["questions_by_attempt_count"] == {1: 3} and summary["intent_only_unknown_attempt_count"] == 1


def test_issue_before_request_intent_is_resumable(setup_batch, monkeypatch):
    folder, lock, campaign, config = setup_batch
    args = folder, lock, campaign, "chat", config
    calls = []
    def request(req, timeout):
        calls.append(req.full_url)
        return fake_reply(req, timeout)
    monkeypatch.setattr("urllib.request.urlopen", request)
    def local_failure(self):
        raise OSError("local pre-send failure")
    with monkeypatch.context() as patch:
        patch.setattr(Model, "_before_request", local_failure)
        with pytest.raises(RuntimeError, match="never sent"):
            run_batch(*args, workers=1, limit=1)
    assert calls == []
    assert run_batch(*args, workers=1, limit=1)["attempts_frozen"] == 1
    assert run_batch(*args, workers=1, limit=1)["attempts_frozen"] == 1 and len(calls) == 1
    case = campaign / "shards" / lock["episode_ids"][0]
    assert len(list(case.glob("*/manifest.json"))) == 2
    assert len(list(case.glob("*/request-intent"))) == 1

def test_failure_audit_distinguishes_no_final_text_from_unparseable_text(setup_batch, monkeypatch):
    folder, lock, campaign, config = setup_batch
    # Length-limited chat completions can return a null final body and a
    # reasoning channel, or an empty string that reaches AMA's Decision parser.
    outcomes = iter([None, "", TimeoutError("fixture connection timed out"), "valid"])

    def request(req, timeout):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome == "valid":
            return fake_reply(req, timeout)
        response = {"model": "mock-served", "choices": [{"finish_reason": "length", "message": {
            "role": "assistant", "content": outcome, "reasoning_content": "fixture reasoning"}}]}
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr("urllib.request.urlopen", request)
    run_batch(folder, lock, campaign, "chat", config, workers=1)
    result = merge_campaign(folder, lock, campaign)
    summary = audit(Path(result["run"]), load_dataset(folder, with_targets=True), lock)
    assert summary["termination_counts"] == {"api_error": 2, "invalid_decision": 1, "completed": 1}
    assert summary["execution_failure_reasons"] == {"missing_final_text_length": 1, "transport_timeout": 1}
    assert sum(summary["execution_failure_reasons"].values()) == summary["execution_failure_count"] == 2
    assert summary["delivery_evidence"] == {"provider_response": 3, "unconfirmed": 1}
