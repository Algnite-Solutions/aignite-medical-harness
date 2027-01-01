import json

import pytest

from ama.evaluation.grounding import GroundingEvaluation, evidence, judgments
from ama.evaluation.grounding.export import write_tables
from ama.evaluation.llm_judge import LLMJudge, grading_prompt
from ama.evaluation.schemas import GroundingConfig
from ama.trajectory import Trajectory


def trace(citations, summary="X and Y suggest Z"):
    panel = {
        "evidence_id": "panel",
        "results": [{"evidence_id": i, "label": i, "value": v} for i, v in (("X", 2), ("Y", 3))],
    }
    return Trajectory(
        run_id="run",
        episode_id="case",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": s}
                    for s in [
                        "instruction",
                        "task",
                        "history",
                        "first\nsecond",
                        'Currently citeable evidence IDs: ["hpi"]',
                    ]
                ],
            },
            {"role": "assistant", "tool_calls": [{"id": "call", "function": {"name": "laboratory_results"}}]},
            {
                "role": "tool",
                "tool_call_id": "call",
                "content": json.dumps(panel) + '\nCiteable evidence IDs: ["panel","X","Y"]',
            },
            {"role": "tool", "content": "future"},
        ],
        turns=[{"turn_index": 0, "observation_id": "obs", "message_index": 3}],
        decisions=[
            {"turn_id": "obs", "answer": "secret", "reasoning_summary": summary, "citations": citations}
        ],
        events=[
            {
                "kind": "evidence_release",
                "source": "tool",
                "turn_id": "obs",
                "tool_call_id": "call",
                "evidence_ids": ["panel", "X", "Y"],
            },
            {"kind": "evidence_release", "source": "observation", "turn_id": "obs", "evidence_ids": ["hpi"]},
        ],
        metadata={"observations": {"obs": {"message_range": [0, 4], "termination": "completed"}}},
    )


def evaluator(replies):
    requests = []

    def complete(messages, *, response_format):
        requests.append((messages[1]["content"], response_format["json_schema"]))
        return json.dumps(next(replies))

    judge = LLMJudge(complete, prompt_key="grounding_verifier")
    return GroundingEvaluation(GroundingConfig(), judge=judge), requests


def extract(*items):
    return {
        "components": [
            {"prefix": "X and Y", "targets": [{"focus": f, "statement_type": k} for f, k in items]}
        ]
    }


def result(eid, support, kind="factual"):
    return {"evidence_id": eid, "support": support, "statement_type": kind}


def test_cited_target(tmp_path):
    ev, requests = evaluator(
        iter(
            [
                extract(("X", "factual"), ("Y", "inferential"), ("suggest Z", "factual")),
                result("L1", "S"),
                result(None, "U"),
                result("L1", None, "inferential"),
            ]
        )
    )
    (row,) = ev.evaluate(trace(["X", "unreleased"]))
    assert row.score == 1 and row.metrics["deferred"] == 2
    assert row.metadata["unresolved_citation_ids"] == ["unreleased"]
    assert requests[0][0] == "X and Y suggest Z"
    assert len(requests) == 4
    for user, schema in requests[1:]:
        data = json.loads(user)
        assert set(data) == {"answer", "target", "records", "lab_columns"}
        assert data["answer"].count("<target>") == 1 and "secret" not in user
        assert list(data["records"]) == ["L1"]
        assert schema["schema"]["properties"]["evidence_id"]["anyOf"][0]["enum"] == ["L1"]
    assert ev.summarize([row])["scored_facts"] == 1
    assert ev.snapshot()["grading_prompt"] == grading_prompt("grounding_verifier")
    write_tables(tmp_path, [row])
    a, b, c = map(json.loads, (tmp_path / "facts.jsonl").read_text().splitlines())
    assert a["citation"] == "X"
    assert b["support"] == "U" and b["gated_support"] is None
    assert c["gated_support"] is None


@pytest.mark.parametrize(
    "bad", [result("L2", "S"), result(None, "C"), result(None, None), result(None, "S", "inferential"), {}]
)
def test_invalid_verification(bad):
    ev, _ = evaluator(iter([extract(("X", "factual")), bad]))
    (row,) = ev.evaluate(trace(["X"]))
    assert row.incomplete and row.metrics["invalid"] == 1 and row.metrics["scored_facts"] == 0


@pytest.mark.parametrize("citations,keys", [([], []), (["panel"], ["L1", "L2"]), (["hpi"], ["T1.1", "T1.2"])])
def test_sources(citations, keys):
    ev, requests = evaluator(iter([extract(("X", "factual")), result(None, "U")]))
    (row,) = ev.evaluate(trace(citations))
    assert list(json.loads(requests[1][0])["records"]) == keys
    assert row.score == 0


def test_exact_offsets_and_duplicates():
    raw = judgments.Extraction.model_validate(
        extract(("a", "factual"), ("é", "inferential"), ("é", "factual"))
    )
    located, skipped, starts = judgments.locate("aa é", raw.components)
    assert starts == [] and skipped == ["F1.1", "F1.3"]
    assert [(t["source"], t["start"], t["end"]) for t in located] == [("unique", 3, 4)]


def test_skip_and_failure():
    ev, requests = evaluator(iter([extract(("X", "inferential")), result(None, "U")]))
    assert ev.evaluate(trace([], ""))[0].metadata["skip_reason"] == "empty_summary"
    assert ev.evaluate(trace([], "<target>"))[0].incomplete
    assert not requests
    (row,) = ev.evaluate(trace([]))
    assert not row.incomplete and row.score is None and row.metadata["skip_reason"] == "all_deferred"


def test_image_attachment_does_not_renumber_tool_sources():
    tr = trace(["X"])
    view = evidence.extract_evidence(tr, "obs", 0, ["X"])
    view.evidence.insert(1, {"id": "M2", "source": "observation", "image_count": 1, "text": ""})
    view.evidence[-1]["id"] = "M3"
    records, _, _ = evidence.cited_records(tr, view)
    assert records["L1"][0] == "E2"


def tool_records(*calls):
    items = [{"source": name, "evidence_ids": [cid], "text": body} for name, cid, body in calls]
    ids = [cid for _, cid, _ in calls]
    view = evidence.EvidenceView("obs", 0, items, ids, ids, [])
    records, mapping, _ = evidence.cited_records(trace([]), view)
    assert len(view.evidence) == len(calls)
    return records, mapping


def test_imaging_site_stays_with_each_line_and_legacy_fields_are_optional():
    report = {"evidence_id": "i", "modality": "CT", "text": "A\nB"}
    site = {"region": "Abdomen", "exam_name": "Liver CT"}
    records, mapping = tool_records(
        ("imaging", "i", json.dumps({**report, **site})),
        ("imaging", "i", json.dumps(report)),
    )
    for key, line in (("T1.1", "A"), ("T1.2", "B")):
        assert records[key] == {"ref": "E1", "source": "CT", "text": line, **site}
        assert mapping[key] == "i"
    assert records["T2.1"] == {"ref": "E2", "source": "CT", "text": "A"}


def test_verifier_receives_one_scoped_finding_with_original_citation():
    tr = trace(["test-3"])
    tr.messages[1]["tool_calls"][0]["function"]["name"] = "get_test"
    tr.messages[2]["content"] = 'Biopsy:\nEndometrial Biopsy:\n  Finding: X\nCiteable evidence IDs: ["test-3"]'
    tr.events[0]["evidence_ids"] = ["test-3"]
    ev, requests = evaluator(iter([extract(("X", "factual")), result("T2.3", "S")]))
    (row,) = ev.evaluate(tr)
    records = json.loads(requests[1][0])["records"]
    assert list(records) == ["T2.3"]
    assert records["T2.3"]["headings"] == ["Biopsy", "Endometrial Biopsy"]
    assert row.metadata["targets"][0]["citation"] == "test-3"


def test_duplicate_tool_releases_keep_first_record_and_original_numbering():
    call = ("exam_and_test_findings", "exam-findings", "A")
    records, mapping = tool_records(call, call, (call[0], "other", "A"), (call[0], call[1], "B"))
    assert mapping == {"T1.1": "exam-findings", "T3.1": "other", "T4.1": "exam-findings"}
    assert records["T1.1"]["ref"] == "E1"
    assert records["T4.1"]["ref"] == "E4"


def test_repeated_panel_keeps_distinct_rows_even_when_values_match():
    tr = trace(["panel"])
    view = evidence.extract_evidence(tr, "obs", 0, ["panel"])
    panel = view.evidence[-1]
    panel["text"] = json.dumps({
        "evidence_id": "panel", "results": [{"evidence_id": i, "value": 2} for i in ("X", "Y")]
    })
    view.evidence.append(dict(panel))
    records, mapping, _ = evidence.cited_records(tr, view)
    assert list(records) == ["L1", "L2"]
    assert mapping == {"L1": "panel", "L2": "panel"}


@pytest.mark.parametrize("tool", ["get_test", "get_examination"])
def test_check_result_keeps_its_own_heading_path(tool):
    body = "Biopsy:\nEndometrial Biopsy:\n  Result: A\n  Details:\n    Finding: B\nOther:\n  Result: C\nNote: D"
    records, mapping = tool_records((tool, "test-3", body))
    assert list(records) == ["T1.3", "T1.5", "T1.7", "T1.8"]
    assert records["T1.3"]["text"] == "Result: A"
    assert records["T1.3"]["headings"] == ["Biopsy", "Endometrial Biopsy"]
    assert records["T1.5"]["headings"] == ["Biopsy", "Endometrial Biopsy", "Details"]
    assert records["T1.7"]["headings"] == ["Biopsy", "Other"]
    assert records["T1.8"]["headings"] == ["Biopsy"]
    assert set(mapping.values()) == {"test-3"}


def test_unstructured_lines_stay_independent_and_blank_lines_keep_offsets():
    body = "Test:\nSection:\n\n  -\n    Value: first\nSection B:\n  Value: second"
    records, _ = tool_records(("get_test", "test", body), ("physical_examination", "exam", "A:\nB"))
    assert list(records) == ["T1.5", "T1.7", "T2.1", "T2.2"]
    assert records["T1.5"]["headings"] == ["Test", "Section"]
    assert records["T1.7"]["headings"] == ["Test", "Section B"]
    assert "headings" not in records["T2.2"]


def test_registered_grounding_requires_a_judge():
    from pathlib import Path

    from ama.evaluation.base import BaseEvaluation
    from ama.evaluation.dispatch import DIMENSIONS

    assert DIMENSIONS["grounding"] is GroundingEvaluation
    assert issubclass(GroundingEvaluation, BaseEvaluation)
    with pytest.raises(ValueError, match="missing judge_model"):
        LLMJudge.from_config(GroundingConfig(), Path("ama.json"), 60)


def test_partial_failure_preserves_valid_rows_but_invalidates_episode():
    ev, _ = evaluator(iter([extract(("X", "factual"), ("Y", "factual")), result("L1", "S"), {}]))
    (row,) = ev.evaluate(trace(["X"]))
    assert row.incomplete and row.metadata["trajectory_score"] is None
    assert row.metrics["invalid"] == row.metrics["scored_facts"] == 1
    assert ev.summarize([row])["valid_target_precision"] == 1


def test_empty_summary_does_not_use_final_answer():
    ev, requests = evaluator(iter([]))
    (row,) = ev.evaluate(trace(["X"], "  "))
    assert not requests and not row.incomplete
    assert row.metadata["trajectory_score"] is None
    assert ev.summarize([row])["valid_target_precision"] is None


def test_packaged_prompts_are_used_for_their_own_stage():
    messages = []
    replies = iter([extract(("X", "factual")), result("L1", "S")])

    def complete(history, *, response_format):
        messages.append(history[0]["content"])
        return json.dumps(next(replies))

    judge = LLMJudge(complete, prompt_key=GroundingConfig.prompt_key)
    evaluation = GroundingEvaluation(judge=judge)
    (row,) = evaluation.evaluate(trace(["X"]))
    assert row.score == 1
    assert messages == [grading_prompt("grounding_extractor"), grading_prompt("grounding_verifier")]
    assert messages == [evaluation.snapshot()["extractor_prompt"], evaluation.snapshot()["grading_prompt"]]
