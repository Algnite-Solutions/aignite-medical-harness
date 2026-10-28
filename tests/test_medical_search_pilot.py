from scripts.medical_search_pilot import retrieval_records, summarize


def test_empty_retrieval_and_partial_error_are_distinct():
    history = [{"role": "assistant", "tool_calls": [
        {"id": "a", "function": {"name": "pubmed_search", "arguments": "{}"}},
        {"id": "b", "function": {"name": "guideline_search", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "[]"},
        {"role": "tool", "tool_call_id": "b",
         "content": '{"error":"online failed","results":[{"title":"local result"}]}'}]
    records = retrieval_records(history)
    assert [r["outcome"] for r in records] == ["empty", "error"]
    assert records[1]["result"]["results"] == [{"title": "local result"}]


def test_paired_comparison_excludes_transport_failures_and_unattempted_cases():
    def row(correct, status="completed"):
        return {"termination": status, "metrics": {
            "diagnosis_accuracy_auto": {"num": correct}, "needs_review": 0},
            "tool_calls": {}, "elapsed_seconds": 1, "usage": None}
    progress = {"a/baseline": row(0), "a/search": row(1),
                "b/baseline": row(1), "b/search": row(0, "api_error")}
    summary = summarize(progress, ["a", "b", "c"])
    assert summary["paired"] == {"search_only_correct": 1}
    assert summary["search"]["completed"] == 1
    assert summary["search"]["accuracy_completed"] == 1
    assert summary["search"]["accuracy_all_selected"] == 1 / 3


def test_pacing_retries_only_429_with_identical_request(monkeypatch):
    from scripts import medical_search_pilot as pilot
    from ama.model import Model, ModelError
    monkeypatch.setenv('TEST_KEY', 'test')
    sleeps, received = [], []
    monkeypatch.setattr(pilot.time, 'sleep', sleeps.append)
    def complete(self, history, **kwargs):
        received.append((history, kwargs))
        if len(received) == 1:
            raise ModelError('rate limited', http_status=429)
        return {'role': 'assistant', 'content': 'answer'}
    monkeypatch.setattr(Model, 'complete', complete)
    model = pilot.PacedModel('test', {'base_url': 'https://example.invalid', 'model': 'test', 'api_key_env': 'TEST_KEY'}, request_interval=12)
    history = [{'role': 'user', 'content': 'question'}]
    assert model.complete(history, tool_choice='none')['content'] == 'answer'
    assert received[0] == received[1] and received[0][0] is history
    assert 30 in sleeps


def test_pacing_does_not_retry_other_errors_or_valid_answers(monkeypatch):
    import pytest
    from scripts import medical_search_pilot as pilot
    from ama.model import Model, ModelError
    monkeypatch.setenv('TEST_KEY', 'test')
    monkeypatch.setattr(pilot.time, 'sleep', lambda _: None)
    received = []
    def complete(self, history, **kwargs):
        received.append(history)
        raise ModelError('bad request', http_status=400)
    monkeypatch.setattr(Model, 'complete', complete)
    model = pilot.PacedModel('test', {'base_url': 'https://example.invalid', 'model': 'test', 'api_key_env': 'TEST_KEY'})
    with pytest.raises(ModelError):
        model.complete([])
    assert len(received) == 1
