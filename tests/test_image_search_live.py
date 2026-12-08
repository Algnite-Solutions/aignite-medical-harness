"""Opt-in real retrieval check; deterministic model, no provider calls.

RUN_MEDHEB_LIVE_TESTS=1 plus MEDHEB_LIVE_DATASET, MEDHEB_LIVE_EPISODE,
MEDHEB_QUERY_LOOKUP and the usual API connection/key settings are required.
No patient identifiers, reports, images or credentials are printed or committed.
"""
import json
import os
from pathlib import Path
import time

import pytest

from ama.agent import Agent
from ama.data import load_dataset
from ama.runner import render
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls


@pytest.mark.skipif(os.environ.get("RUN_MEDHEB_LIVE_TESTS") != "1",
                    reason="Real retrieval service check is explicitly opt-in")
def test_real_service_report_reaches_agent():
    root = Path(os.environ["MEDHEB_LIVE_DATASET"])
    episode_id = os.environ["MEDHEB_LIVE_EPISODE"]
    dataset = load_dataset(root, with_targets=False)
    episode = next(e for e in dataset.episodes if e.id == episode_id)
    assert len(episode.turns) == 1
    tools = load_tools("src/ama/image_search_tools.py", dataset_dir=root, episode_id=episode_id)
    image_id = tools[0].parameters["properties"]["image_id"]["enum"][0]
    model = FakeModel(calls(call("image_search", json.dumps({"image_id": image_id, "top_k": 2}), id="live-search")),
                      "Integration probe complete; no clinical prediction was generated.")
    agent = Agent(model, tools=tools)
    started = time.monotonic()
    agent.chat(render(episode.turns[0], root))
    tool_messages = [m for m in agent.history if m.get("role") == "tool"]
    assert len(tool_messages) == 1
    message = tool_messages[0]
    assert message["tool_call_id"] == "live-search"
    # Agent appends a citation footer after the original JSON tool result.
    payload, _ = json.JSONDecoder().raw_decode(message["content"])
    assert "error" not in payload, payload.get("error", "")
    assert payload["results"], "Live probe requires at least one matching reference"
    assert all(isinstance(r["report"], str) and r["report"].strip() for r in payload["results"])
    assert agent.evidence_ids == {r["evidence_id"] for r in payload["results"]}
    assert message in model.requests[1][0]
    summary = {
        "status": "passed", "model_driver": "FakeModel", "provider_calls": 0,
        "real_http_retrieval": True, "reports_reached_model_context": True,
        "unique_citations": len(agent.evidence_ids), "results": len(payload["results"]),
        "archive_report_sources": sum(r["report_path"].startswith("archive:") for r in payload["results"]),
        "collection": payload["collection"], "gallery_size": payload.get("gallery_size"),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "same_patient_excluded": payload["same_patient_excluded"],
        "identical_image_excluded": payload["identical_image_excluded"],
    }
    print(json.dumps(summary))
