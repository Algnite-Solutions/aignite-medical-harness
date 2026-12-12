"""MIMIC-CDM import, tool and evaluation contracts."""

import json
from pathlib import Path

import pytest

from ama.cli import main
from ama.data import load_dataset, validate_dataset
from ama.importers.mimic_cdm import TABLES, MimicCDMScorer, import_mimic_cdm
from ama.model import Model
from ama.runner import execute
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls, decision
from tests.support.mimic_cdm import _csv, _source


def test_two_datasets_are_valid_and_targets_hidden(tmp_path):
    source = _source(tmp_path / "source")
    out = tmp_path / "processed"
    report = import_mimic_cdm(source, out)
    assert report["admissions"] == 2
    for name in ("mimic_cdm_interactive", "mimic_cdm_full_info"):
        folder = out / name
        assert validate_dataset(folder) == []
        ds = load_dataset(folder, with_targets=True)
        assert len(ds.episodes) == 2 and len(ds.targets) == 2
        assert "appendectomy" not in (folder / "episodes.jsonl").read_text()
        assert "appendectomy" not in (folder / "cases.jsonl").read_text()
    interactive = load_dataset(out / "mimic_cdm_interactive")
    assert [e.id for e in interactive.episodes[0].turns[0].evidence] == ["hpi"]
    full = load_dataset(out / "mimic_cdm_full_info")
    assert len(full.episodes[0].turns[0].evidence) == 5
    with pytest.raises(FileExistsError):
        import_mimic_cdm(source, out)


def test_episode_tools_are_bound_and_tool_data_hashed(tmp_path):
    out = tmp_path / "processed"
    import_mimic_cdm(_source(tmp_path / "source"), out)
    folder = out / "mimic_cdm_interactive"
    tools_file = Path("src/ama/importers/mimic_cdm_tools.py")
    tools1 = {t.name: t for t in load_tools(tools_file, dataset_dir=folder, episode_id="1")}
    tools2 = {t.name: t for t in load_tools(tools_file, dataset_dir=folder, episode_id="2")}
    assert set(tools1) == {"physical_examination", "laboratory_results", "microbiology",
                           "list_imaging", "imaging"}
    assert "tenderness A" in tools1["physical_examination"].invoke("{}").text
    assert tools1["physical_examination"].invoke("{}").evidence_ids == ["physical-examination"]
    assert "tenderness B" in tools2["physical_examination"].invoke("{}").text
    labs = json.loads(tools1["laboratory_results"].invoke("{}").text)["results"]
    assert tools1["laboratory_results"].invoke("{}").evidence_ids == ["laboratory-tests", "lab-100"]
    assert [(row["label"], row["value"], row["fluid"]) for row in labs] == [
        ("White blood cells", "12", "Blood")]
    catalog = json.loads(tools1["list_imaging"].invoke("{}").text)["reports"]
    assert catalog == [{"report_id": "imaging-1", "modality": "CT", "region": "Abdomen",
                        "exam_name": "CT abdomen"}]
    assert "finding" not in json.dumps(catalog)
    assert tools1["list_imaging"].invoke("{}").evidence_ids == []
    report = json.loads(tools1["imaging"].invoke('{"report_id":"imaging-1"}').text)
    assert report["evidence_id"] == "imaging-1" and "finding A" in report["text"]
    assert tools1["imaging"].invoke('{"report_id":"imaging-1"}').evidence_ids == ["imaging-1"]
    assert "finding B" not in tools1["imaging"].invoke('{"report_id":"imaging-1"}').text
    with pytest.raises(ValueError, match="unknown imaging report ID"):
        tools1["imaging"].invoke('{"report_id":"imaging-2"}')

    model = FakeModel(calls(call("physical_examination", "{}")),
                      decision(answer={"diagnosis": "appendicitis", "treatment_plan": "surgery"},
                               citations=["hpi"]))
    run = execute(folder, model, episode_ids=["1"], tools_path=tools_file,
                  runs_root=tmp_path / "runs")
    manifest = json.loads((run / "manifest.json").read_text())
    assert "dataset_sha256" not in manifest
    assert manifest["tools"] == str(tools_file.resolve())
    assert json.loads((run / "decisions.jsonl").read_text())["decision"]["answer"]["diagnosis"] \
        == "appendicitis"
    dataset = load_dataset(folder, with_targets=True)
    dataset.episodes = dataset.select(episode_id="1")
    rows = {"1": [json.loads((run / "decisions.jsonl").read_text())]}
    scorer = MimicCDMScorer()
    assert scorer.score(dataset, rows).aggregate["diagnosis_accuracy"].value == 1
    rows["1"][0]["decision"]["answer"] = "appendicitis"
    aggregate = scorer.score(dataset, rows).aggregate
    assert aggregate["diagnosis_accuracy"].value == 1
    assert aggregate["answer_object_format"].value == 0


@pytest.fixture
def diagnosis_run(tmp_path: Path) -> Path:
    out = tmp_path / "processed"
    import_mimic_cdm(_source(tmp_path / "source"), out)
    model = FakeModel(
        decision(answer={"diagnosis": "appendicitis"}, citations=["hpi"]),
        decision(answer={"diagnosis": "possible cholecystitis", "treatment_plan": "PLAN_MARKER"},
                 citations=["hpi"]),
    )
    return execute(out / "mimic_cdm_interactive", model, episode_ids=["1", "2"], runs_root=tmp_path / "runs")


@pytest.mark.parametrize("options, reply, score", [
    pytest.param([], {"verdict": "partial", "reason": "qualified answer"}, 0.5, id="rubric"),
    pytest.param(["--judge-mode", "medval_risk"], {"risk_level": 2}, 0.75, id="medval_risk"),
])
def test_eval_judge_scores_only_diagnosis_and_preserves_accuracy(
    diagnosis_run, monkeypatch, options, reply, score,
):
    judge = FakeModel(json.dumps(reply))
    monkeypatch.setattr(Model, "from_config", lambda *args, **kwargs: judge)

    assert main(["eval", str(diagnosis_run), "--judge-model", "fake-judge", *options]) == 0
    scored = json.loads((diagnosis_run / "metrics.json").read_text())["scored"]
    assert scored["scorer"] == "mimic_cdm"
    assert scored["primary_metric"] == "diagnosis_accuracy"
    aggregate = scored["aggregate"]
    assert aggregate["diagnosis_accuracy"]["value"] == 0.5
    assert aggregate["treatment_scored"] is False
    assert aggregate["llm_judge"] == {"num": 1 + score, "den": 2, "value": (1 + score) / 2}
    assert aggregate["llm_judge_parse_rate"] == {"num": 1, "den": 1, "value": 1.0}
    judged = scored["per_episode"]["2"]["turns"][0]["evaluators"]["llm_judge"]
    assert judged["score"] == score
    for key, value in reply.items():
        assert judged["metadata"][key] == value

    # The exact match needs no model call. Only the second diagnosis goes to the judge.
    assert len(judge.requests) == 1
    history, _ = judge.requests[0]
    prompt = history[-1]["content"]
    assert "Reference answer: cholecystitis" in prompt
    assert "Candidate answer: possible cholecystitis" in prompt
    assert "PLAN_MARKER" not in json.dumps(history)


def test_eval_open_qa_scores_diagnosis_text(diagnosis_run):
    assert main(["eval", str(diagnosis_run), "--scorer", "open_qa"]) == 0
    scored = json.loads((diagnosis_run / "metrics.json").read_text())["scored"]
    assert scored["scorer"] == "open_qa"
    assert scored["primary_metric"] == "exact_match"
    assert scored["aggregate"]["exact_match"] == {"num": 1, "den": 2, "value": 0.5}
    # The second prediction shares one of its two tokens with the one-token reference.
    assert scored["aggregate"]["token_f1"]["value"] == pytest.approx((1 + 2 / 3) / 2)


@pytest.mark.parametrize("default_scorer", [None, "open_qa"])
def test_explicit_mimic_scorer_reads_diagnosis_without_mimic_default(diagnosis_run, default_scorer):
    manifest = json.loads((diagnosis_run / "manifest.json").read_text())
    config = Path(manifest["dataset_dir"]) / "eval.json"
    if default_scorer is None:
        config.unlink()
    else:
        config.write_text(json.dumps({"scorer": default_scorer}))

    assert main(["eval", str(diagnosis_run), "--scorer", "mimic_cdm"]) == 0
    scored = json.loads((diagnosis_run / "metrics.json").read_text())["scored"]
    assert scored["primary_metric"] == "diagnosis_accuracy"
    assert scored["aggregate"]["diagnosis_accuracy"]["value"] == 0.5
    assert scored["aggregate"]["exact_match"]["value"] == 0.5


def test_checksum_manifest_is_not_required(tmp_path):
    source = _source(tmp_path / "source")
    _csv(source / "physical_examination.csv", TABLES["physical_examination"], [
        {"hadm_id": "1", "pe": "updated exam A"},
        {"hadm_id": "2", "pe": "updated exam B"}])
    import_mimic_cdm(source, tmp_path / "processed")
    assert "updated exam A" in (tmp_path / "processed" / "mimic_cdm_full_info"
                                / "episodes.jsonl").read_text()


def test_malformed_source_still_fails_before_output(tmp_path):
    source = _source(tmp_path / "source")
    (source / "physical_examination.csv").write_text("wrong,columns\n1,exam\n")
    with pytest.raises(ValueError, match="expected columns"):
        import_mimic_cdm(source, tmp_path / "processed")
    assert not (tmp_path / "processed").exists()
