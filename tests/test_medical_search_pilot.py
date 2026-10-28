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
