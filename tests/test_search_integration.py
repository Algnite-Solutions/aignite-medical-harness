import json

from ama import image_analysis_tools as vision
from ama.runner import execute
from ama.tools import load_tools
from fakes import FakeModel, call, calls, decision
from test_data import write_dataset


def test_text_adapter_keeps_the_experiment_tool_set_fixed():
    tools = load_tools("examples/medical_text_tools.py")
    assert [t.name for t in tools] == ["pubmed_search", "guideline_search", "paper_fulltext", "clinical_trial_search"]
    assert all(t.on_images is None for t in tools)
    assert "analyze_images" in {t.name for t in load_tools("src/ama/medical_tools.py")}


def test_reserved_final_answer_preserves_delegated_image_evidence(tmp_path, monkeypatch):
    (tmp_path / "image.png").write_bytes(b"test image")
    write_dataset(tmp_path, [{"id": "ep", "turns": [{"id": "t1", "evidence": [
        {"id": "scan", "file": "image.png"}]}]}])
    (tmp_path / "instructions.txt").write_text("Describe the released scan.")
    expert = FakeModel("scan: observation")
    tool = vision.make_image_analysis_tool(model_factory=lambda: expert)
    monkeypatch.setattr("ama.runner.load_tools", lambda *a, **kw: [tool])
    requests = [calls(call("analyze_images", '{"query":"Inspect","image_ids":["scan"]}', f"read-{i}"))
                for i in range(7)]
    answer = json.dumps({"turn_id": "t1", "answer": {"observation": "finding"},
                         "citations": ["scan"], "reasoning_summary": "Supported by released scan."})
    model = FakeModel(*requests, answer)
    run = execute(tmp_path, model, episode_ids=["ep"], runs_root=tmp_path / "runs",
                  tools_path="src/ama/image_analysis_tools.py", max_calls=8, reserve_final_call=True)
    row = json.loads((run / "decisions.jsonl").read_text())
    assert row["termination"] == "completed" and row["decision"]["citations"] == ["scan"]
    assert model.tool_choices == [None] * 7 + ["none"]
    assert len(expert.requests) == 1  # The reader caches identical requests.
    assert all(part.get("type") != "image" for history, _ in model.requests
               for m in history if isinstance(m.get("content"), list) for part in m["content"])
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["reserve_final_call"] is True
