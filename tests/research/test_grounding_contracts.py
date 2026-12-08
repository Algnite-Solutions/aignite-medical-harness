import pytest
from pydantic import ValidationError

from ama.data import Dataset, DatasetInfo, Episode, EvalConfig, TargetRecord, Turn
from ama.evidence.contracts import GroundedReply, RecordClaimsRequest, RecordClaimsResult
from ama.importers.mimic_cdm import PATHOLOGIES
from ama.scorer import REGISTRY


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
    [],
    [{"claim": "  ", "evidence_ids": []}],
    [{"claim": "A claim"}],
    [{"claim": "A claim", "evidence_ids": [2]}],
    [{"claim": "A claim", "evidence_ids": [" "]}],
    [{"claim": "A claim", "evidence_ids": [" exam:e1"]}],
    [{"claim": "A claim", "evidence_ids": ["exam:e1\n"]}],
    [{"claim": "A claim", "evidence_ids": [], "targets": ["legacy"]}],
])
def test_record_claims_rejects_an_invalid_payload(claims):
    with pytest.raises(ValidationError):
        RecordClaimsRequest.model_validate({"claims": claims})


def test_record_claims_result_requires_one_id_per_claim():
    with pytest.raises(ValidationError, match="recorded must match"):
        RecordClaimsResult(recorded=2, evidence_ids=["claim:c1"])


@pytest.mark.parametrize("visible", [{"claim:c1"}, {"lab:e1"}])
def test_v3_normalizer_flags_citations_outside_the_visible_set(visible):
    reply = GroundedReply.model_validate({
        "answer": {"value": "A", "evidence_ids": ["claim:c1"]},
        "reasoning": [{"text": "The tool returned supporting material.", "evidence_ids": ["lab:e1"]}],
    })
    decision, checks = reply.normalize("t1", visible)
    assert decision["turn_id"] == "t1"
    assert checks["citations"] == "invalid"
    assert checks["unknown_citation_ids"] == sorted({"claim:c1", "lab:e1"} - visible)


def test_grounded_reply_preserves_the_mimic_cdm_scorer_contract(tmp_path):
    episode = Episode(id="synthetic-case", turns=[Turn(id="t1", evidence=[])])
    info = DatasetInfo(schema="ama-dataset", name="synthetic", splits={"test": [episode.id]})
    target = TargetRecord(id=episode.id, turns={"t1": {"answer": {"label": "appendicitis"}}})
    config = EvalConfig(scorer="classification_top1", rules={"labels": list(PATHOLOGIES)})
    dataset = Dataset(tmp_path, info, [episode], {episode.id: target}, eval_config=config)
    reply = GroundedReply.model_validate({
        "answer": {"value": {"label": "appendicitis"}, "evidence_ids": ["claim:c1"]},
        "reasoning": [
            {"text": "The examination supports the diagnosis.", "evidence_ids": ["exam:e1", "claim:c1"]},
            {"text": "The lab result provides additional context.", "evidence_ids": ["lab:e1"]},
        ],
    })

    decision, checks = reply.normalize("t1", {"exam:e1", "claim:c1", "lab:e1"})
    metrics = REGISTRY[config.scorer](dataset, {episode.id: [
        {"turn_id": "t1", "decision": decision, "termination": "completed"},
    ]})

    assert decision["answer"] == {"label": "appendicitis"}
    assert decision["citations"] == ["claim:c1", "exam:e1", "lab:e1"]
    assert decision["reasoning_summary"] == "\n".join(unit.text for unit in reply.reasoning)
    assert checks["strict_compliance"] and checks["citations"] == "valid"
    assert checks["turn_id_source"] == "runtime_current_observation"
    assert checks["supplied_legacy_turn_ids"] == []
    assert [unit.evidence_ids for unit in reply.to_claims()] == [
        ["claim:c1"], ["exam:e1", "claim:c1"], ["lab:e1"],
    ]
    assert metrics["aggregate"]["accuracy"] == {"num": 1, "den": 1, "value": 1.0}


def test_grounded_reply_can_pass_an_abstention_to_the_existing_parser():
    reply = GroundedReply.model_validate({
        "answer": {"value": None, "evidence_ids": []},
        "reasoning": [{"text": "The available material is inconclusive.", "evidence_ids": []}],
    })

    decision, checks = reply.normalize("t1", set())

    assert decision["answer"] is None
    assert decision["citations"] == []
    assert checks["citations"] == "empty"


def test_grounded_reply_requires_an_evidence_id_array_for_each_payload_unit():
    with pytest.raises(ValidationError, match=r"reasoning\.0\.evidence_ids"):
        GroundedReply.model_validate({
            "answer": {"value": "A", "evidence_ids": []},
            "reasoning": [{"text": "The task does not require evidence."}],
        })


@pytest.mark.parametrize(("answer_ids", "reasoning_ids"), [(["exam:1"], []), ([], ["exam:1"])])
def test_abstention_rejects_evidence_before_normalization(answer_ids, reasoning_ids):
    with pytest.raises(ValidationError, match="abstention"):
        GroundedReply.model_validate({
            "answer": {"value": None, "evidence_ids": answer_ids},
            "reasoning": [{"text": "The available material is inconclusive.", "evidence_ids": reasoning_ids}],
        })


def test_visual_annotations_and_dataset_extensions_survive_claim_export():
    payload = {
        "answer": {"value": "left", "evidence_ids": []},
        "reasoning": [{
            "text": "The marker is inside the region.",
            "evidence_ids": ["image:a"],
            "boxes": [{"evidence_id": "image:a", "region": {"left": 1, "top": 2, "right": 3, "bottom": 4}}],
            "extensions": {"slake.example": {"fixture": True}},
        }],
    }
    answer, reasoning = GroundedReply.model_validate(payload).to_claims()
    assert answer.evidence_ids == []
    assert reasoning.boxes[0].evidence_id == "image:a"
    assert reasoning.extensions == {"slake.example": {"fixture": True}}
    payload["reasoning"][0]["boxes"][0]["evidence_id"] = "image:b"
    with pytest.raises(ValidationError, match="cited image"):
        GroundedReply.model_validate(payload)
