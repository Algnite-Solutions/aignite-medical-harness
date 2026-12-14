from tests.support.mimic_cdm import _source, _csv
import json
from pathlib import Path

import pytest

from ama.data import load_dataset, validate_dataset
from ama.importers.mimic_cdm import TABLES, import_mimic_cdm, primary_diagnosis
from ama.runner import execute
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls, decision


def test_two_datasets_are_valid_and_targets_hidden(tmp_path):
    source = _source(tmp_path / "source")
    out = tmp_path / "processed"
    report = import_mimic_cdm(source, out)
    assert report["admissions"] == 2
    for name in ("classification", "open_qa"):
        folder = out / name
        assert validate_dataset(folder) == []
        ds = load_dataset(folder, with_targets=True)
        assert len(ds.episodes) == 2 and len(ds.targets) == 2
        assert set(ds.info.splits) == {"all"}
        assert "appendectomy" not in (folder / "episodes.jsonl").read_text()
        assert "appendectomy" not in (folder / "cases.jsonl").read_text()
        assert [e.id for e in ds.episodes[0].turns[0].evidence] == ["hpi"]
        assert ds.targets["1"].turns["t1"]["evaluator"] == name
    assert report["outputs"] == [str(out / mode) for mode in ("classification", "open_qa")]
    assert json.loads((out / "benchmark.json").read_text())["sampling"] == "all"
    with pytest.raises(FileExistsError):
        import_mimic_cdm(source, out)


def test_episode_tools_are_bound_and_tool_data_hashed(tmp_path):
    out = tmp_path / "processed"
    import_mimic_cdm(_source(tmp_path / "source"), out)
    folder = out / "open_qa"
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
                      decision(answer="appendicitis",
                               citations=["hpi"]))
    run = execute(folder, model, episode_ids=["1"], tools_path=tools_file,
                  runs_root=tmp_path / "runs")
    manifest = json.loads((run / "manifest.json").read_text())
    assert "dataset_sha256" not in manifest
    assert manifest["tools"] == str(tools_file.resolve())
    assert json.loads((run / "decisions.jsonl").read_text())["decision"]["answer"] == "appendicitis"


def test_checksum_manifest_is_not_required(tmp_path):
    source = _source(tmp_path / "source")
    _csv(source / "physical_examination.csv", TABLES["physical_examination"], [
        {"hadm_id": "1", "pe": "updated exam A"},
        {"hadm_id": "2", "pe": "updated exam B"}])
    import_mimic_cdm(source, tmp_path / "processed")
    assert "updated exam A" in (tmp_path / "processed" / "open_qa"
                                / "cases.jsonl").read_text()


def test_malformed_source_still_fails_before_output(tmp_path):
    source = _source(tmp_path / "source")
    (source / "physical_examination.csv").write_text("wrong,columns\n1,exam\n")
    with pytest.raises(ValueError, match="expected columns"):
        import_mimic_cdm(source, tmp_path / "processed")
    assert not (tmp_path / "processed").exists()


def test_balanced_sample_is_reproducible_and_uses_the_paired_import(tmp_path):
    from tests.support.dataset_contracts import mimic_cdm

    full, benchmark, _ = mimic_cdm(tmp_path, None)
    raw = tmp_path / "raw"
    a, b = tmp_path / "a", tmp_path / "b"
    import_mimic_cdm(raw, a, per_class=25)
    import_mimic_cdm(raw, b, per_class=25, seed=42)
    locked = json.loads((a / "benchmark.json").read_text())
    assert locked == json.loads((b / "benchmark.json").read_text())
    assert locked["per_class"] == 25 and locked["seed"] == 42
    ids = locked["episode_ids"]
    assert len(ids) == len(set(ids)) == 100
    cohort = json.loads(benchmark.read_text())
    assert cohort["sample"] == locked["sample"] == {"seed": 42, "per_class": 25, "episode_ids": ids}
    assert len(cohort["episode_ids"]) == 104
    assert ids != [eid for eid in cohort["episode_ids"] if eid in ids]
    for mode in ("classification", "open_qa"):
        task = load_dataset(full.parent / mode)
        assert [ep.id for ep in task.select(split="all")] == cohort["episode_ids"]
        assert [ep.id for ep in task.select(split="sample")] == ids
        assert load_dataset(a / mode).info.splits == {"all": ids, "sample": ids}
    custom = tmp_path / "custom"
    import_mimic_cdm(raw, custom, per_class=25, seed=43)
    assert "sample" not in load_dataset(custom / "open_qa").info.splits
    assert "sample" not in json.loads((custom / "benchmark.json").read_text())
    with pytest.raises(ValueError, match="per-class"):
        import_mimic_cdm(raw, tmp_path / "invalid", per_class=1, limit=1)
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("document,expected,flag", [
    ("Primary Diagnosis:\n====\n1. Acute appendicitis with perforation\nSecondary: anemia",
     "Acute appendicitis with perforation", None),
    ("Primary: acute appendicitis Secondary diagnoses: anemia", "acute appendicitis", None),
    ("Acute appendicitis\nAnemia", "Acute appendicitis", "unclear_line_boundary"),
    ("Appendicitis with\nperforation", "Appendicitis with perforation", "unclear_line_boundary"),
    ("Primary diagnoses: Appendicitis and pancreatitis", "Appendicitis", "plural_heading"),
    ("Primary: pancreatitis\nSecondary: appendicitis", "pancreatitis", "pathology_mismatch"),
    ("Possible appendicitis", "Possible appendicitis", "ambiguous_primary"),
])
def test_primary_diagnosis_excludes_secondary_entries_and_flags_ambiguity(document, expected, flag):
    primary, flags = primary_diagnosis(document, "appendicitis")
    assert primary == expected
    assert (flag in flags) if flag else not flags


@pytest.mark.parametrize("document", ["", "Primary:\nSecondary: appendicitis"])
def test_missing_primary_is_never_replaced_with_the_label(document):
    with pytest.raises(ValueError, match="missing primary"):
        primary_diagnosis(document, "appendicitis")
