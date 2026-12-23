"""AgentClinic OpenQA contracts using synthetic cases and offline models."""
import hashlib
import json
from pathlib import Path

import pytest

from ama.data import load_eval_config
from ama.evaluation.dispatch import evaluate_run
from ama.importers.agentclinic import import_agentclinic
from ama.runner import execute
from ama.tools import load_tools
from ama.trajectory import TrajectoryReader
from tests.support.fakes import FakeModel, call, calls

TOOLS = Path("src/ama/importers/agentclinic_tools.py")


@pytest.mark.parametrize("variant", ["medqa", "mimiciv", "spec", "lang"])
def test_osce_openqa(tmp_path, variant):
    row = {"OSCE_Examination": {
        "Patient_Actor": {"Symptoms": ["fever", "cough"]},
        "Physical_Examination_Findings": {"Lungs": "crackles"},
        "Test_Results": {"Chest_Xray": {"finding": "consolidation"}},
        "Correct_Diagnosis": "Pneumonia",
    }}
    if variant == "lang":
        row.update(id="one-en", language="en", pair_id="one")
    if variant == "spec":
        row.update(id="one", specialty="Pulmonology")
    source = tmp_path / "source.jsonl"
    source.write_text(json.dumps(row))
    out = tmp_path / variant
    key = f"agentclinic-{variant}-0001"
    splits_file = None
    if variant == "spec":
        splits_file = tmp_path / "splits.json"
        splits_file.write_text(json.dumps({
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "splits": {"primary": [key]},
        }))
    import_agentclinic(variant, source, out, splits_file=splits_file)
    episode = json.loads((out / "episodes.jsonl").read_text())
    assert "Pneumonia" not in json.dumps(episode) + (out / "cases.jsonl").read_text()
    if variant == "lang":
        assert "Answer in English" in episode["turns"][0]["observation"]
    if variant == "spec":
        assert json.loads((out / "dataset.json").read_text())["splits"]["primary"] == [key]
        source.write_text(json.dumps({**row, "id": "different-source"}))
        with pytest.raises(ValueError, match="SHA-256"):
            import_agentclinic(variant, source, tmp_path / "other", splits_file=splits_file)
        assert json.loads((out / "import_report.json").read_text())["metadata"][key]["specialty"] == "Pulmonology"

    tools = {t.name: t for t in load_tools(TOOLS, dataset_dir=out, episode_id=key)}
    catalog = tools["list_tests"].invoke("{}")
    assert not catalog.evidence_ids and "consolidation" not in catalog.text
    assert "consolidation" in tools["get_test"].invoke('{"test_id":"test-1"}').text

    agent = FakeModel(
        calls(call("get_examination", '{"exam_id":"exam-1"}')),
        json.dumps({"answer": "Pneumonia", "citations": ["hpi", "exam-1"],
                    "reasoning_summary": "Fever and crackles."}),
    )
    run = execute(out, agent, episode_ids=[key], tools_path=TOOLS, runs_root=tmp_path / "runs")
    trace, = TrajectoryReader(run).read()
    assert trace.decisions[0].answer == "Pneumonia"
    config = load_eval_config(out / "eval.json")
    assert config.answer.judge_model == "dgx-qwen36-judge"
    assert json.loads((out / "eval.json").read_text())["answer"]["judge_prompt"] == "rubric"
    assert (out / "DATASET_CARD.md").is_file() and (out / "DATASET_CARD.zh-CN.md").is_file()
    assert (out / "LICENSE.txt").is_file()
    if variant in {"mimiciv", "spec", "lang"}:
        assert "not an official AgentClinic release" in (out / "DATASET_CARD.md").read_text()
    judge = FakeModel('{"verdict":"correct","reason":"Exact match."}')
    result = evaluate_run(run, config, dimension="answer", judge_models={"answer": judge})
    metrics = json.loads((result / "metrics.json").read_text())
    assert metrics["dimensions"]["answer"]["aggregate"]["open_qa"]["strict_accuracy"]["value"] == 1.0


def test_nejm_question_split_and_image(tmp_path):
    source = tmp_path / "source.jsonl"
    rows = []
    for i, question in enumerate(["the most likely diagnosis", "the best treatment"], 1):
        rows.append(json.dumps({
            "question": f"Hidden findings. Which of the following is {question}?",
            "patient_info": "Patient with rash.", "physical_exams": "Vesicles.",
            "answers": [{"text": "option", "correct": True}],
            "image_url": f"https://example.org/images?id=IC{i}",
            "type": ["CT scan", "hist/path"],
        }))
        (tmp_path / f"00{i}_IC{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]))
    source.write_text("\n".join(rows))
    out = tmp_path / "nejm"
    import_agentclinic("nejm", source, out, images_dir=tmp_path)
    splits = json.loads((out / "dataset.json").read_text())["splits"]
    first, second = splits["all"]
    assert splits["sample"] == splits["diagnosis"] == [first]
    assert splits["non_diagnosis"] == [second]
    episodes = list(map(json.loads, (out / "episodes.jsonl").read_text().splitlines()))
    assert episodes[1]["turns"][0]["observation"] == "What is the best treatment?"
    assert (out / "DATASET_CARD.md").is_file() and (out / "DATASET_CARD.zh-CN.md").is_file()
    assert "NEJM" in (out / "LICENSE.txt").read_text(encoding="utf-8")
    for i, key in enumerate(splits["all"], 1):
        tools = {t.name: t for t in load_tools(TOOLS, dataset_dir=out, episode_id=key)}
        catalog = tools["list_imaging"].invoke("{}")
        assert not catalog.evidence_ids
        assert json.loads(catalog.text) == {
            "images": [{"image_id": "image-1", "modalities": ["CT scan", "hist/path"]}]
        }
        image = tools["request_image"].invoke('{"image_id":"image-1"}')
        assert Path(image.images[0]).read_bytes() == (tmp_path / f"00{i}_IC{i}.jpg").read_bytes()
        assert image.evidence_ids == ["image-1"]
        with pytest.raises(ValueError, match="list_imaging"):
            tools["request_image"].invoke('{"image_id":"missing"}')
