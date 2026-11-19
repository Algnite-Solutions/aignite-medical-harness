"""Opt-in tests against the real Agent, Qwen services and medical providers.

Run from the repository root after establishing the AI Studio SSH forwards::

    RUN_API_TESTS=1 AISTUDIO_API_KEY=local \
      HTTPS_PROXY=http://127.0.0.1:13678 HTTP_PROXY=http://127.0.0.1:13678 \
      NO_PROXY=127.0.0.1,localhost,::1 \
      AMA_E2E_OUTPUT_DIR=local_data/aistudio/medical_e2e \
      .venv/bin/python -m pytest tests/test_medical_tools_e2e.py -v -s

These tests use no mocks, response substitutions or test-level retries. They
check successful tool execution and whether the final response quotes returned
source content; they do not establish medical generation accuracy. Sampling
settings come unchanged from ama.json. Each case writes its
complete messages, events, configuration and outcome even when it fails.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

import pytest

from ama.agent import Agent
from ama.model import Model, image
from ama.tools import load_tools


REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "ama.json"
IMAGE_ID = "image-ROCOv2_2023_test_000001"
IMAGE_PATH = REPO / "datasets/rocov2_demo/artifacts/ROCOv2_2023_test_000001.jpg"

pytestmark = [
    pytest.mark.api,
    pytest.mark.skipif(os.environ.get("RUN_API_TESTS") != "1",
                       reason="Real services are opt-in: set RUN_API_TESTS=1"),
]

CASES = [
    ("pubmed_search", {"query": "psoriasis", "retmax": 1, "abstract": True},
     "Copy the returned article's exact PMID and title, then summarize its abstract briefly."),
    ("paper_fulltext", {"pmcid": "PMC7092803", "section": "abstract", "max_chars": 2000},
     "Copy the returned PMCID and article title, then summarize the returned abstract briefly."),
    ("clinical_trial_search", {"condition": "diabetes", "max_results": 1},
     "Copy the returned study's exact NCT ID, title, recruitment status, at least one registered condition and last_update date. "
     "Do not infer individual eligibility or site availability."),
    ("analyze_images", {
        "query": "Briefly describe visible structures and uncertainties in this image. "
                 "Identify the image by its exact supplied Image ID; do not give a definitive diagnosis.",
        "image_ids": [IMAGE_ID],
    }, "Copy the exact image evidence ID and summarize the tool's observations and uncertainty. "
       "Also quote one continuous verbatim prose passage from the returned analysis, at least "
       "20 characters excluding the image ID, inside <evidence_quote>...</evidence_quote>."),
]


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _successful_payload(name, result, final):
    """Check successful content and its actual use in the final response."""
    assert result["status"] == "returned", result
    payload = json.loads(result["content"].split("\nCiteable evidence IDs:", 1)[0])
    assert not isinstance(payload, dict) or "error" not in payload, payload
    normalized_final = " ".join(final.split())
    if name == "pubmed_search":
        assert isinstance(payload, list) and payload, payload
        row = payload[0]
        assert re.fullmatch(r"[1-9]\d*", row["pmid"]) and row["title"], row
        assert isinstance(row["abstract"], str) and row["abstract"].strip(), row
        assert row["url"].startswith("https://pubmed.ncbi.nlm.nih.gov/"), row
        assert row["pmid"] in normalized_final and " ".join(row["title"].split()) in normalized_final
        return [row["pmid"], row["title"]]
    if name == "guideline_search":
        assert isinstance(payload, list) and payload, payload
        online = [row for row in payload if row.get("source") == "europepmc"]
        assert online, "No live Europe PMC results; local guidelines alone do not pass this test"
        assert all(row.get("title") and row.get("url", "").startswith("https://") for row in online), online
        cited = [row for row in online if row["url"] in normalized_final
                 and " ".join(row["title"].split()) in normalized_final]
        assert cited, "Final response must copy both URL and title from the same online guideline"
        return [identifier for row in cited for identifier in (row["url"], row["title"])]
    if name == "paper_fulltext":
        assert isinstance(payload, dict) and payload.get("pmcid") == "PMC7092803", payload
        assert payload.get("title") and payload.get("sections"), payload
        assert any(section.get("text", "").strip() for section in payload["sections"]), payload
        assert any(section.get("id") == "abstract" for section in payload["sections"]), payload
        assert payload["pmcid"] in normalized_final and " ".join(payload["title"].split()) in normalized_final
        return [payload["pmcid"], payload["title"]]
    if name == "clinical_trial_search":
        assert isinstance(payload, list) and payload, payload
        row = payload[0]
        assert re.fullmatch(r"NCT\d{8}", row["nct_id"]) and row["title"], row
        assert row.get("status") and row["url"].startswith("https://clinicaltrials.gov/study/"), row
        assert all(" ".join(row[key].split()) in normalized_final for key in ("nct_id", "title", "status"))
        assert row.get("conditions") and any(" ".join(condition.split()) in normalized_final for condition in row["conditions"])
        if row.get("last_update"):
            assert row["last_update"] in final
        return [row["nct_id"], row["title"], row["status"]]
    assert name == "analyze_images"
    assert isinstance(payload, dict) and payload.get("analysis", "").strip(), payload
    assert payload["image_ids"] == [IMAGE_ID] and payload["model"] == "qwen35-b", payload
    metadata = result["metadata"]
    assert metadata["status"] == "completed" and metadata["cached"] is False, metadata
    assert metadata["finish_reason"] not in {"length", "max_tokens"}, metadata
    assert isinstance(metadata.get("reasoning_content"), str) and metadata["reasoning_content"].strip(), metadata
    assert "reasoning_content" not in payload, "Expert reasoning must stay in trace metadata"
    assert IMAGE_ID in final
    quotes = re.findall(r"<evidence_quote>(.*?)</evidence_quote>", final, flags=re.DOTALL)
    assert len(quotes) == 1, "Final response must contain one explicit evidence_quote"
    quote = " ".join(quotes[0].split())
    assert len(quote.replace(IMAGE_ID, "").strip()) >= 20, "Quote must include at least 20 characters of analysis prose"
    assert quote in " ".join(payload["analysis"].split()), "Quote must be a continuous passage from the actual tool analysis"
    return [IMAGE_ID, quote]


@pytest.mark.parametrize("name,arguments,summary_instruction", CASES, ids=[case[0] for case in CASES])
def test_real_agent_medical_tool_roundtrip(tmp_path, name, arguments, summary_instruction):
    root = Path(os.environ.get("AMA_E2E_OUTPUT_DIR", str(tmp_path))).expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = root / f"{stamp}-{name}"
    output.mkdir(parents=True)
    trace_path = output / "trace.jsonl"
    trace_path.touch()
    print(f"\nE2E evidence: {output}", flush=True)
    events = []
    agent = model = None
    outcome = {"tool": name, "arguments": arguments, "passed": False}
    _write_json(output / "case.json", {**outcome, "summary_instruction": summary_instruction})

    def observe(kind, value):
        event = {"sequence": len(events) + 1, "time": datetime.now(timezone.utc).isoformat(),
                 "kind": kind, **copy.deepcopy(value)}
        events.append(event)
        with trace_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        _write_json(output / "messages.json", agent.history)
        print(f"[{name}] step={event.get('step')} {kind}", flush=True)

    try:
        configs = json.loads(CONFIG.read_text(encoding="utf-8"))["models"]
        _write_json(output / "model_config.json", {
            "config_path": str(CONFIG), "main_model": "qwen35", "main_timeout": 600,
            "main": configs["qwen35"], "expected_vision": configs["qwen35-b"],
            "vision_environment": {key: os.environ.get(key) for key in (
                "AMA_VISION_MODEL", "AMA_VISION_CONFIG", "AMA_VISION_TIMEOUT", "AMA_VISION_MAX_TOKENS")},
        })
        model = Model.from_config("qwen35", CONFIG, timeout=600)
        assert model.config.get("chat_template_kwargs", {}).get("enable_thinking") is True
        available = load_tools(REPO / "src/ama/medical_tools.py")
        tool = next(tool for tool in available if tool.name == name)
        prompt = (f"Actually call {name} exactly once using these exact JSON arguments: "
                  f"{json.dumps(arguments, ensure_ascii=False)}. After its result arrives, "
                  f"give a concise final answer. {summary_instruction} "
                  "Do not fabricate results, silently switch parameters or retry a failed request.")
        message = prompt
        if name == "analyze_images":
            assert os.environ.get("AMA_VISION_MODEL", "qwen35-b") == "qwen35-b"
            vision_config = Path(os.environ.get("AMA_VISION_CONFIG", "ama.json")).expanduser().resolve()
            assert vision_config == CONFIG, "Run from repository root, using its ama.json for the expert"
            assert tool.on_images is not None
            tool.on_images({IMAGE_ID: IMAGE_PATH})
            message = [prompt, f"Image ID: {IMAGE_ID}", image(IMAGE_PATH)]
        agent = Agent(model, tools=[tool], max_calls=4, on_trace=observe,
                      system="You are testing a real tool integration. Follow the requested tool name and "
                             "arguments exactly. Invoke it once through structured tool_calls before "
                             "answering. Base your final answer on the actual returned content and copy "
                             "the requested source identifier exactly. Report errors honestly; do not retry.")
        final = agent.chat(message)
        outcome["final"] = final
        assert isinstance(final, str) and final.strip()
        assert [event["kind"] for event in events] == [
            "model_start", "model_response", "tool_call", "tool_result", "model_start", "model_response",
        ], "Expected one real tool call followed by a final model response; inspect trace.jsonl"
        first, requested, returned, last = events[1], events[2], events[3], events[5]
        assert first["step"] == requested["step"] == returned["step"] == 1
        assert events[4]["step"] == last["step"] == 2
        assert requested["name"] == returned["name"] == name
        assert json.loads(requested["arguments"]) == arguments, requested
        assert requested["tool_call_id"] == returned["tool_call_id"]
        assert first["tool_calls"][0]["id"] == requested["tool_call_id"]
        for response in (first, last):
            assert isinstance(response.get("reasoning_content"), str) and response["reasoning_content"].strip(), response
            assert response["reasoning_status"] == "provided", response
            assert response["finish_reason"] not in {"length", "max_tokens"}, response
        assert not last["tool_calls"] and last["content"] == final
        tool_messages = [row for row in agent.history if row["role"] == "tool"]
        assert len(tool_messages) == 1
        assert tool_messages[0]["tool_call_id"] == returned["tool_call_id"]
        assert tool_messages[0]["content"] == returned["content"]
        identifiers = _successful_payload(name, returned, final)
        if name == "analyze_images":
            assert returned["metadata"]["reasoning_content"] not in tool_messages[0]["content"]
        outcome.update(passed=True, cited_source_candidates=identifiers)
    except BaseException as exc:
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _write_json(output / "messages.json", agent.history if agent else [])
        _write_json(output / "model_calls.json", agent.calls if agent else [])
        _write_json(output / "result.json", outcome)
