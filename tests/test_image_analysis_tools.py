import hashlib
import json
from pathlib import Path

import pytest

from ama import image_analysis_tools as vision
from ama.agent import Agent
from ama.data import Turn
from ama.model import ModelError
from ama.runner import execute, render
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls, decision
from tests.support.data import write_dataset


def files(tmp_path):
    paths = {}
    for key in ("image_01", "image_02"):
        path = tmp_path / f"{key}.png"
        path.write_bytes(b"image fixture: " + key.encode())
        paths[key] = path
    return paths


def payload(tool, query="Inspect this image.", ids=None):
    return tool.invoke(json.dumps({"query": query, "image_ids": ids or ["image_01"]}))


def test_visual_expert_is_stateless_single_image_and_returns_only_text(tmp_path):
    paths = files(tmp_path)
    expert = FakeModel("image_01: first view.", "Uncertain finding in image_02.")
    expert.last_usage = {"total_tokens": 123}
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(paths)
    first = payload(tool)
    result = json.loads(first.text)
    assert first.images == [] and first.evidence_ids == ["image_01"]
    assert result["image_ids"] == ["image_01"] and result["usage"]["total_tokens"] == 123
    assert result["images"][0]["sha256"] == hashlib.sha256(paths["image_01"].read_bytes()).hexdigest()
    history, definitions = expert.requests[0]
    assert definitions is None and [row["role"] for row in history] == ["system", "user"]
    parts = history[1]["content"]
    assert [part["type"] for part in parts] == ["text", "text", "image"]
    assert parts[1]["text"] == "Image ID: image_01"
    payload(tool, query="Inspect only the second image.", ids=["image_02"])
    assert len(expert.requests[1][0]) == 2
    assert "Inspect this image" not in json.dumps(expert.requests[1][0])
    assert "image_01" not in json.dumps(expert.requests[1][0])


def test_identical_requests_are_cached_but_changed_pixels_are_not(tmp_path):
    paths = files(tmp_path)
    expert = FakeModel("First answer", "Changed-image answer")
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(paths)
    assert not json.loads(payload(tool).text)["cached"]
    cached = json.loads(payload(tool).text)
    assert cached["cached"] and cached["usage"] is None and cached["duration_ms"] == 0
    assert len(expert.requests) == 1
    paths["image_01"].write_bytes(b"changed pixels")
    assert not json.loads(payload(tool).text)["cached"]
    assert len(expert.requests) == 2


def test_expert_reasoning_is_traced_and_cached_without_entering_main_context(tmp_path):
    reasoning = "Inspect image_01 first, then distinguish the bright region from background."
    expert = FakeModel({"role": "assistant", "reasoning_content": reasoning,
                        "content": "image_01: a bright region."})
    expert.last_finish_reason = "stop"
    expert.last_usage = {"total_tokens": 50}
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(files(tmp_path))
    first = payload(tool)
    assert first.metadata["reasoning_content"] == reasoning
    assert first.metadata["finish_reason"] == "stop"
    assert first.metadata["content"] == "image_01: a bright region."
    assert first.metadata["status"] == "completed" and not first.metadata["cached"]
    assert reasoning not in first.text
    first.metadata["reasoning_content"] = "caller mutation"
    cached = payload(tool)
    assert cached.metadata["reasoning_content"] == reasoning
    assert cached.metadata["cached"] and cached.metadata["usage"] is None
    assert cached.metadata["duration_ms"] == 0 and len(expert.requests) == 1

    main = FakeModel(calls(call("analyze_images", json.dumps({
        "query": "Inspect this image.", "image_ids": ["image_01"]}))), "Summarized observation.")
    agent = Agent(main, tools=[tool])
    assert agent.chat("Inspect image_01.") == "Summarized observation."
    assert reasoning not in json.dumps(main.requests)
    assert "image_01: a bright region." in json.dumps(main.requests)


@pytest.mark.parametrize("analysis", [None, "A partial observation"])
def test_token_limit_retains_partial_reasoning_but_never_releases_evidence(tmp_path, analysis):
    reply = {"role": "assistant", "reasoning_content": "Unfinished image reasoning", "content": analysis}
    expert = FakeModel(reply, reply)
    expert.last_finish_reason = "length"
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(files(tmp_path))
    result = payload(tool)
    assert "token limit" in json.loads(result.text)["error"]
    assert result.evidence_ids == []
    assert result.metadata["reasoning_content"] == "Unfinished image reasoning"
    assert result.metadata["content"] == analysis
    assert result.metadata["finish_reason"] == "length" and result.metadata["status"] == "error"
    assert "Unfinished image reasoning" not in result.text
    payload(tool)
    assert len(expert.requests) == 2  # Incomplete output must not become a cached success.


def test_reasoning_without_final_analysis_is_recorded_as_error(tmp_path):
    expert = FakeModel({"role": "assistant", "reasoning_content": "Reasoning only", "content": ""})
    expert.last_finish_reason = "stop"
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(files(tmp_path))
    result = payload(tool)
    assert "nonempty text analysis" in json.loads(result.text)["error"]
    assert not result.evidence_ids and result.metadata["status"] == "error"
    assert result.metadata["reasoning_content"] == "Reasoning only"
    assert result.metadata["finish_reason"] == "stop"


@pytest.mark.parametrize("override,expected", [(None, 16384), ("2048", 2048)])
def test_expert_uses_configured_output_budget_unless_explicitly_overridden(tmp_path, monkeypatch, override, expected):
    if override is None:
        monkeypatch.delenv("AMA_VISION_MAX_TOKENS", raising=False)
    else:
        monkeypatch.setenv("AMA_VISION_MAX_TOKENS", override)
    expert = FakeModel("Observation.")
    expert.config = dict(expert.config, max_tokens=16384)
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(files(tmp_path))
    result = payload(tool)
    assert result.metadata["model_config"]["max_tokens"] == expected
    assert expert.config["max_tokens"] == expected


@pytest.mark.parametrize("arguments", [
    {"query": "", "image_ids": ["image_01"]},
    {"query": "x", "image_ids": []}, {"query": "x", "image_ids": "image_01"},
    {"query": "x", "image_ids": ["image_01", "image_01"]},
    {"query": "x", "image_ids": ["image_01", "image_02"]},
    {"query": "x", "image_ids": ["future-image"]},
    {"query": "x", "image_ids": ["../another-case.png"]},
    {"query": "x" * 4001, "image_ids": ["image_01"]},
])
def test_invalid_or_unreleased_inputs_never_reach_expert(tmp_path, arguments):
    tool = vision.make_image_analysis_tool(model_factory=lambda: pytest.fail("Unexpected model creation"))
    tool.on_images(files(tmp_path))
    with pytest.raises(ValueError):
        tool.invoke(json.dumps(arguments))


def test_upload_size_and_format_are_checked_before_model_creation(tmp_path, monkeypatch):
    tool = vision.make_image_analysis_tool(model_factory=lambda: pytest.fail("Unexpected model creation"))
    paths = files(tmp_path)
    tool.on_images(paths)
    monkeypatch.setattr(vision, "MAX_IMAGE_BYTES", 2)
    with pytest.raises(ValueError, match="24 MiB"):
        payload(tool)
    unsupported = tmp_path / "animation.gif"
    unsupported.write_bytes(b"gif")
    tool.on_images({"gif": unsupported})
    with pytest.raises(ValueError, match="PNG/JPG"):
        payload(tool, ids=["gif"])


def test_failed_expert_requests_return_errors_and_consume_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(vision, "MAX_EXPERT_CALLS", 1)
    expert = FakeModel(ModelError("model endpoint returned HTTP 429", http_status=429))
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    tool.on_images(files(tmp_path))
    result = payload(tool)
    assert "HTTP 429" in json.loads(result.text)["error"] and result.evidence_ids == []
    assert result.metadata["status"] == "error" and result.metadata["model"] == expert.name
    assert result.metadata["reasoning_content"] is None and result.metadata["finish_reason"] is None
    with pytest.raises(ValueError, match="request limit reached"):
        payload(tool)
    assert len(expert.requests) == 1


@pytest.mark.parametrize("reply", ["", calls(call("unexpected"))])
def test_invalid_expert_replies_do_not_release_evidence(tmp_path, reply):
    tool = vision.make_image_analysis_tool(model_factory=lambda: FakeModel(reply))
    tool.on_images(files(tmp_path))
    result = payload(tool)
    assert "error" in json.loads(result.text) and result.evidence_ids == []


def test_long_analysis_is_bounded(tmp_path):
    tool = vision.make_image_analysis_tool(model_factory=lambda: FakeModel("a" * 7000))
    tool.on_images(files(tmp_path))
    result = json.loads(payload(tool).text)
    assert len(result["analysis"]) == 6000 and result["truncated"]


def test_factory_binds_fresh_image_state_per_episode(tmp_path):
    first = load_tools("src/ama/image_analysis_tools.py", episode_id="first")[0]
    second = load_tools("src/ama/image_analysis_tools.py", episode_id="second")[0]
    first.on_images(files(tmp_path))
    with pytest.raises(ValueError, match="not been released"):
        payload(second)


def test_default_reader_uses_remote_qwen35(monkeypatch):
    monkeypatch.delenv("AMA_VISION_MODEL", raising=False)
    monkeypatch.delenv("AMA_VISION_CONFIG", raising=False)
    monkeypatch.delenv("AMA_VISION_TIMEOUT", raising=False)
    seen = []
    monkeypatch.setattr(vision.Model, "from_config", lambda *args, **kwargs: seen.append((args, kwargs)))
    vision._default_model()
    assert seen == [(("qwen35-b", "ama.json"), {"timeout": 600})]


@pytest.mark.parametrize("mode", ["run", "chat"])
def test_runner_withholds_pixels_and_delivers_each_image_through_tool(tmp_path, monkeypatch, mode):
    paths = files(tmp_path)
    episode = {"id": "ep", "turns": [
        {"id": "t1", "evidence": [{"id": "image_01", "file": paths["image_01"].name}]},
        {"id": "t2", "evidence": [{"id": "image_02", "file": paths["image_02"].name}]},
    ]}
    write_dataset(tmp_path, [episode])
    (tmp_path / "instructions.txt").write_text("Describe the visible images.", encoding="utf-8")
    expert = FakeModel("image_01: observation.", "image_02: observation.")
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    monkeypatch.setattr("ama.runner.load_tools", lambda *args, **kwargs: [tool])
    original = Path.open

    def guard(path, *args, **kwargs):
        assert path.name not in {"targets.jsonl", "eval.json", "provenance.jsonl"}
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    model = FakeModel(
        calls(call("analyze_images", '{"query":"Inspect future image","image_ids":["image_02"]}', "future")),
        calls(call("analyze_images", '{"query":"Inspect first image","image_ids":["image_01"]}', "first")),
        decision(citations=["image_01"]),
        calls(call("analyze_images", '{"query":"Inspect second image","image_ids":["image_02"]}', "second")),
        decision("t2", citations=["image_02"]),
    )
    inputs = iter(["/next", "/quit"])
    run = execute(tmp_path, model, mode=mode, episode_ids=["ep"], runs_root=tmp_path / "runs",
                  tools_path="src/ama/image_analysis_tools.py", input_fn=lambda _: next(inputs))
    history = json.loads((run / "messages.json").read_text(encoding="utf-8"))["ep"]
    assert len(expert.requests) == 2
    assert "image_02" not in expert.requests[0][0][1]["content"][0]["text"]
    # Pixels are withheld from the core; only the visual tool can inspect them.
    assert not any(part.get("type") == "image" for row in history if isinstance(row.get("content"), list)
                   for part in row["content"])
    starts = [json.loads(line) for line in (run / "diagnostics.jsonl").read_text().splitlines()
              if json.loads(line)["kind"] == "episode_start"]
    assert starts[0]["image_delivery"] == "tool_only"
    results = [json.loads(row["content"].split("\nCiteable")[0]) for row in history if row["role"] == "tool"]
    assert "error" in results[0] and results[1]["analysis"] == "image_01: observation."
    if mode == "run":
        first_user = next(row["content"] for row in history if row["role"] == "user")
        tail = [part["text"] for part in first_user if part.get("type") == "text"][-1]
        assert 'Currently citeable evidence IDs: []' in tail
        records = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
        assert all(row["termination"] == "completed" for row in records)


def test_default_render_still_delivers_original_image(tmp_path):
    path = files(tmp_path)["image_01"]
    turn = Turn.model_validate({"id": "t1", "evidence": [{"id": "image_01", "file": path.name}]})
    assert any(isinstance(part, dict) and part.get("type") == "image" for part in render(turn, tmp_path))


def test_text_only_core_never_receives_images(tmp_path, monkeypatch):
    """A core model with vision=False must get a text catalog, not image parts,
    while the inspecting tool still sees the pixels."""
    from ama.runner import delivery_mode

    paths = files(tmp_path)
    turn = Turn.model_validate({"id": "t1", "evidence": [{"id": "image_01", "file": paths["image_01"].name}]})
    closer = vision.make_image_analysis_tool(model_factory=lambda: FakeModel("image_01: observed."))
    # Both vision-capable and text-only cores receive only the ID catalog.
    assert delivery_mode([closer], model_sees_images=True) == "tool_only"
    assert delivery_mode([closer], model_sees_images=False) == "tool_only"

    parts = render(turn, tmp_path, tools=[closer], model_sees_images=False)
    assert not any(isinstance(part, dict) for part in parts)          # no image parts
    assert any(isinstance(part, str) and "NOT visible to you" in part
               and "analyze_images" in part for part in parts)

    episode = {"id": "ep", "turns": [
        {"id": "t1", "evidence": [{"id": "image_01", "file": paths["image_01"].name}]}]}
    write_dataset(tmp_path, [episode])
    (tmp_path / "instructions.txt").write_text("Describe the visible images.", encoding="utf-8")
    expert = FakeModel("image_01: bright ring with central dot.")
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    monkeypatch.setattr("ama.runner.load_tools", lambda *a, **k: [tool])

    class TextOnlyModel(FakeModel):
        vision = False

    model = TextOnlyModel(
        calls(call("analyze_images", '{"query":"describe","image_ids":["image_01"]}', "c1")),
        decision(answer={"choice": "C"}, citations=["image_01"]),
    )
    run = execute(tmp_path, model, mode="run", episode_ids=["ep"],
                  runs_root=tmp_path / "runs", tools_path="src/ama/image_analysis_tools.py")
    # the core model never saw an image part
    for request_history, _ in model.requests:
        for row in request_history:
            content = row.get("content")
            assert not (isinstance(content, list) and any(
                isinstance(p, dict) and p.get("type") == "image" for p in content))
    # the tool did see it, and the episode completed
    assert len(expert.requests) == 1
    records = [json.loads(line) for line in (run / "decisions.jsonl").read_text().splitlines()]
    assert all(row["termination"] == "completed" for row in records)
    starts = [json.loads(line) for line in (run / "diagnostics.jsonl").read_text().splitlines()
              if json.loads(line)["kind"] == "episode_start"]
    assert starts[0]["image_delivery"] == "tool_only"


def test_tool_only_readers_still_withhold_images(tmp_path):
    from ama.runner import delivery_mode
    from ama.tools import Tool

    path = files(tmp_path)["image_01"]
    turn = Turn.model_validate({"id": "t1", "evidence": [{"id": "image_01", "file": path.name}]})
    keeper = Tool("keeper", "", {}, lambda: None, on_images=lambda _: None)
    closer = Tool("closer", "", {}, lambda: None, on_images=lambda _: None,
                  image_delivery="direct")
    assert delivery_mode([keeper]) == "tool_only"
    assert delivery_mode([closer]) == "direct" and delivery_mode([]) == "direct"
    assert delivery_mode([keeper, closer]) == "tool_only"
    hidden = render(turn, tmp_path, tools=[keeper])
    assert not any(isinstance(part, dict) for part in hidden)
    assert any(isinstance(part, str) and "NOT visible to you" in part and "keeper" in part
               for part in hidden)
    shown = render(turn, tmp_path, tools=[closer])
    assert any(isinstance(part, dict) and part.get("type") == "image" for part in shown)
    assert any(isinstance(part, str) and "Image available via closer" in part for part in shown)
