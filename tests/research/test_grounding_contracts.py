import pytest
from pydantic import ValidationError

from ama.data import Dataset, DatasetInfo, Episode, TargetRecord, Turn
from ama.evidence.contracts import GroundedReply, GroundingEvalResult, RecordClaimsRequest, RecordClaimsResult
from ama.importers.mimic_cdm_benchmark import score_mimic_cdm_open
from ama.runner import parse_decision


def test_record_claims_request_and_result_keep_claim_order():
    claims = [
        {"claim": "The tool returned a result.", "evidence_ids": ["tool:e1"]},
        {"claim": "The unit still needs a source.", "evidence_ids": []},
    ]
    request = RecordClaimsRequest.model_validate({"claims": claims})
    result = RecordClaimsResult(recorded=2, evidence_ids=["claim:c1", "claim:c2"])

    assert request.model_dump() == {"claims": claims}
    assert result.model_dump() == {"recorded": 2, "evidence_ids": ["claim:c1", "claim:c2"]}


@pytest.mark.parametrize("claims", [
    [{"claim": "  ", "evidence_ids": []}],
    [{"claim": "A claim"}],
    [{"claim": "A claim", "evidence_ids": [2]}],
    [{"claim": "A claim", "evidence_ids": [" "]}],
    [{"claim": "A claim", "evidence_ids": [], "targets": ["legacy"]}],
])
def test_record_claims_rejects_an_invalid_payload(claims):
    with pytest.raises(ValidationError):
        RecordClaimsRequest.model_validate({"claims": claims})


def test_record_claims_result_requires_one_id_per_claim():
    with pytest.raises(ValidationError, match="recorded must match"):
        RecordClaimsResult(recorded=2, evidence_ids=["claim:c1"])


@pytest.mark.parametrize("visible", [{"claim:c1"}, {"lab:e1"}])
def test_existing_decision_parser_rejects_citations_outside_the_visible_set(visible):
    reply = GroundedReply.model_validate({
        "answer": {"value": "A", "evidence_ids": ["claim:c1"]},
        "reasoning": [{"text": "The tool returned supporting material.", "evidence_ids": ["lab:e1"]}],
    })
    with pytest.raises(ValueError, match="citations reference unreleased or unknown evidence"):
        parse_decision(reply.to_decision("t1").model_dump_json(), "t1", visible)


def test_grounded_reply_preserves_the_mimic_cdm_scorer_contract(tmp_path):
    episode = Episode(id="synthetic-case", turns=[Turn(id="t1", evidence=[])])
    info = DatasetInfo(schema="ama-dataset", name="synthetic", splits={"test": [episode.id]})
    target = TargetRecord(id=episode.id, turns={"t1": {"answer": {"diagnosis": "appendicitis"}}})
    dataset = Dataset(tmp_path, info, [episode], {episode.id: target}, eval_config=None)
    reply = GroundedReply.model_validate({
        "answer": {"value": {"diagnosis": "Acute appendicitis"}, "evidence_ids": ["claim:c1"]},
        "reasoning": [
            {"text": "The examination supports the diagnosis.", "evidence_ids": ["exam:e1", "claim:c1"]},
            {"text": "The lab result provides additional context.", "evidence_ids": ["lab:e1"]},
        ],
    })

    decision = parse_decision(
        reply.to_decision("t1").model_dump_json(), "t1", {"exam:e1", "claim:c1", "lab:e1"},
    )
    metrics = score_mimic_cdm_open(dataset, {episode.id: [
        {"turn_id": "t1", "decision": decision, "termination": "completed"},
    ]})

    assert decision["answer"] == {"diagnosis": "Acute appendicitis"}
    assert decision["citations"] == ["claim:c1", "exam:e1", "lab:e1"]
    assert decision["reasoning_summary"] == "\n".join(unit.text for unit in reply.reasoning)
    assert metrics["aggregate"]["diagnosis_accuracy_auto"] == {"num": 1, "den": 1, "value": 1.0}


def test_grounded_reply_can_pass_an_abstention_to_the_existing_parser():
    reply = GroundedReply.model_validate({
        "answer": {"value": None, "evidence_ids": []},
        "reasoning": [{"text": "The available material is inconclusive.", "evidence_ids": []}],
    })

    decision = parse_decision(reply.to_decision("t1").model_dump_json(), "t1", set())

    assert decision["answer"] is None
    assert decision["citations"] == []


def test_grounded_reply_requires_an_evidence_id_array_for_each_payload_unit():
    with pytest.raises(ValidationError, match=r"reasoning\.0\.evidence_ids"):
        GroundedReply.model_validate({
            "answer": {"value": "A", "evidence_ids": []},
            "reasoning": [{"text": "The task does not require evidence."}],
        })


@pytest.mark.parametrize(("status", "reason"), [
    ("not_recorded", "missing_grounding_schema"),
    ("incomplete", "missing_events"),
    ("incomplete", "missing_blob"),
])
def test_eval_status_marks_unavailable_grounding_records(status, reason):
    result = GroundingEvalResult(run_id="run-1", review_status=status, review_reason=reason)
    assert result.model_dump() == {"run_id": "run-1", "review_status": status, "review_reason": reason}

    with pytest.raises(ValidationError, match="require a review_reason"):
        GroundingEvalResult(run_id="run-1", review_status=status)


def test_completed_replay_needs_no_failure_reason():
    result = GroundingEvalResult(run_id="run-1", review_status="replay_only")
    assert result.review_reason is None
