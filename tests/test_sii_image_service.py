import json
from threading import Thread

from PIL import Image
import pytest

from ama.image_analysis_tools import SII_IMAGE_TOOL, make_sii_image_tool
from ama.image_service import DESCRIPTION_QUALITY_TARGET, SII_VERSION, ImageServiceClient
from ama.model import ModelError
from ama.sii_image_service import SIIImageService, create_server, sii_prompt, separate_description
from tests.support.fakes import FakeModel, call, calls


@pytest.fixture
def sii_service(tmp_path):
    picture = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(picture)
    state = {"captions": [], "reasoning": [], "requests": [],
             "message": {"content": "A focal opacity is visible in the lower lung.", "reasoning_content": "Actual model CoT."}}

    class CaptionModel:
        config = {"model": "Qwen3.5-9B"}
        last_finish_reason = "stop"
        last_usage = {"completion_tokens": 32}

        def complete(self, history):
            state["captions"].append(history)
            return state["message"]

    def score(reasoning):
        state["reasoning"].append(reasoning)
        return 0.73

    class Service(SIIImageService):
        def analyze(self, payload):
            state["requests"].append({key: value for key, value in payload.items() if key != "image_base64"})
            return super().analyze(payload)

    with create_server(Service(CaptionModel, score), port=0) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", picture, state
        finally:
            server.shutdown()
            worker.join()


def test_stable_sii_tool_returns_description_and_score_without_exposing_reasoning(sii_service):
    url, picture, state = sii_service
    tool = make_sii_image_tool(service_url=url)
    assert tool.name == SII_IMAGE_TOOL
    tool.on_images({"image-1": picture})
    tool.handler.__self__.release_metadata({"image-1": {"modality": "CT", "sub_modality": "HRCT / Thin-slice CT",
                                                      "reference": "hidden caption"}})
    from ama.agent import Agent
    arguments = json.dumps({"query": "private case context", "image_ids": ["image-1"]})
    model = FakeModel(calls(call(tool.name, arguments)), "Final diagnosis: A")
    agent = Agent(model, tools=[tool])
    assert agent.chat("Look at image-1.") == "Final diagnosis: A"
    observation = next(msg["content"] for msg in agent.history if msg["role"] == "tool")
    result, _ = json.JSONDecoder().raw_decode(observation)
    assert result["confidence"] == .73
    assert result["analysis"] == result["answer"] == state["message"]["content"]
    assert result["confidence_details"]["version"] == SII_VERSION
    assert result["confidence_details"]["target"] == DESCRIPTION_QUALITY_TARGET
    assert "Actual model CoT." not in observation
    assert state["reasoning"] == ["Actual model CoT."]
    assert state["requests"][0]["image_metadata"]["modality"] == "CT"
    assert "query" not in state["requests"][0] and "reference" not in str(state["requests"])
    assert "private case context" not in str(state["captions"])
    assert "Modality: CT" in state["captions"][0][1]["content"][0]["text"]
    different_query = {"query": "Check for a second opacity.", "image_ids": ["image-1"]}
    second = json.loads(tool.invoke(json.dumps(different_query)).text)
    assert not second["cached"]
    assert second["request_id"] != result["request_id"]
    assert len(state["captions"]) == len(state["reasoning"]) == 2

    repeated = json.loads(tool.invoke(json.dumps(different_query)).text)
    assert repeated["cached"] and repeated["request_id"] == second["request_id"]
    assert len(state["captions"]) == len(state["reasoning"]) == 2

    spacing_change = {**different_query, "query": different_query["query"] + " "}
    assert not json.loads(tool.invoke(json.dumps(spacing_change)).text)["cached"]
    assert len(state["captions"]) == len(state["reasoning"]) == 3


def test_missing_reasoning_returns_a_caption_without_a_fabricated_score(sii_service):
    url, picture, state = sii_service
    state["message"].pop("reasoning_content")
    response = ImageServiceClient(url).analyze("unused", "image-1", picture, require_sii=True)
    assert response["confidence"] is None and not state["reasoning"]
    assert response["confidence_details"]["reason"] == "missing_actual_reasoning"


def test_alternative_reasoning_formats_do_not_leak_into_caption():
    assert separate_description({"content": "<think>actual</think>caption"}) == ("caption", "actual")
    assert separate_description({"content": "caption", "reasoning": "alternate"}) == ("caption", "alternate")
    with pytest.raises(ValueError, match="incomplete"):
        separate_description({"content": "<think>partial"})


def test_sii_prompt_uses_the_frozen_state_and_answer_slot():
    class Tokenizer:
        def encode(self, label, **kwargs):
            return [ord(label)]

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}
            return messages[0]["content"] + "\n<assistant>"

    result = sii_prompt(Tokenizer(), "A complete unmodified CoT.")
    assert result.startswith("State:\nA complete unmodified CoT.\nQuestion:")
    assert "Options:\n(A) 0: 0.00\n(B) 1: 0.25\n(C) 2: 0.50\n(D) 3: 0.75\n(E) 4: 1.00" in result
    assert result.endswith("The correct answer is (")


def test_a_legacy_score_is_rejected_by_the_sii_tool(sii_service, monkeypatch):
    url, picture, _ = sii_service
    monkeypatch.setattr("ama.sii_image_service.SII_VERSION", "legacy-domain-head")
    expert = make_sii_image_tool(service_url=url)
    expert.on_images({"image-1": picture})
    result = expert.invoke('{"query":"Review.", "image_ids":["image-1"]}')
    assert result.status == "error"
    assert not result.evidence_ids
    assert SII_VERSION in json.loads(result.text)["error"]
