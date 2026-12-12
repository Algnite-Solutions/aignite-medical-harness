import json

import pytest

from ama.cli import main
from ama.data import load_dataset, validate_dataset
from ama.importers.rocov2 import ROCOv2Scorer, import_rocov2
from tests.support.data import example, write_dataset
from tests.support.rocov2 import source_fixture


def test_importer_writes_single_turn_dataset_cards_and_artifacts(tmp_path):
    source = source_fixture(tmp_path)
    out = tmp_path / "out"
    report = import_rocov2(source, out, ids=["ROCO_test_002", "ROCO_test_001"], limit=1)
    assert report["selected_ids"] == ["ROCO_test_002"]
    assert validate_dataset(out) == []
    ds = load_dataset(out, with_targets=True)
    assert ds.eval_config.scorer == "rocov2" and len(ds.episodes) == 1
    evidence = ds.episodes[0].turns[0].evidence[0]
    assert not evidence.text and evidence.file == "artifacts/ROCO_test_002.jpg"
    assert (out / evidence.file).read_bytes() == (source / "test" / "ROCO_test_002.jpg").read_bytes()
    public = json.dumps(ds.episodes[0].model_dump(mode="json"))
    assert "T2 weighted MRI" not in public and "C0024485" not in public
    assert (out / "DATASET_CARD.md").exists() and (out / "DATASET_CARD.zh-CN.md").exists()


def test_importer_cli_and_missing_explicit_id(tmp_path, capsys):
    source = source_fixture(tmp_path)
    out = tmp_path / "cli"
    assert main(["import", "rocov2", "--source", str(source), "--out", str(out),
                 "--id", "ROCO_test_001"]) == 0
    assert "imported ->" in capsys.readouterr().out
    with pytest.raises(ValueError, match="missing"):
        import_rocov2(source, tmp_path / "bad", ids=["not-present"])


def test_rocov2_scorer_normalizes_caption_and_cui_sets(tmp_path):
    out = tmp_path / "out"
    import_rocov2(source_fixture(tmp_path), out, ids=["ROCO_test_001"])
    dataset = load_dataset(out, with_targets=True)
    decisions = {"ROCO_test_001": [{
        "turn_id": "t1", "termination": "completed", "model_calls": 2,
        "usage": "unknown", "duration_ms": 1,
        "decision": {"turn_id": "t1", "answer": {"caption": "ct, CHEST!", "cuis": ["c0000001", "C0040405", "C0040405"]},
                     "citations": ["image-ROCO_test_001"]},
    }]}
    result = ROCOv2Scorer().score(dataset, decisions)
    turn = result.per_episode["ROCO_test_001"].turns[0]
    assert turn.metrics["caption_token_precision"] == 1
    assert turn.metrics["caption_token_recall"] == 0.5
    assert turn.primary_score == pytest.approx(2 / 3)
    assert turn.metrics["cui_f1"] == 1 and turn.metrics["refs_covered"] is True


def test_rocov2_scorer_treats_malformed_answer_as_empty(tmp_path):
    out = tmp_path / "out"
    import_rocov2(source_fixture(tmp_path), out, ids=["ROCO_test_001"])
    dataset = load_dataset(out, with_targets=True)
    decisions = {"ROCO_test_001": [{
        "turn_id": "t1", "termination": "completed", "model_calls": 1,
        "usage": "unknown", "duration_ms": 1,
        "decision": {"turn_id": "t1", "answer": "bad", "citations": []},
    }]}
    result = ROCOv2Scorer().score(dataset, decisions)
    assert result.aggregate["caption_token_f1"].value == 0
    assert result.aggregate["cui_f1"].value == 0


def test_rocov2_micro_f1_pools_counts_before_division(tmp_path):
    write_dataset(tmp_path, [example()], targets=[{"id": "ep", "turns": {
        "t1": {"answer": {"caption": "one", "cuis": ["C1"]}},
        "t2": {"answer": {"caption": "two three four", "cuis": ["C2", "C3"]}},
    }}])
    dataset = load_dataset(tmp_path, with_targets=True)
    decisions = {"ep": [
        {"turn_id": "t1", "decision": {"answer": {"caption": "one", "cuis": ["C1"]}}},
        {"turn_id": "t2", "decision": {"answer": {"caption": "five six seven", "cuis": ["C4", "C5"]}}},
    ]}
    report = ROCOv2Scorer().score(dataset, decisions)
    assert [turn.primary_score for turn in report.per_episode["ep"].turns] == [1, 0]
    assert report.primary_metric == "caption_token_f1"
    assert report.aggregate["caption_token_f1"].value == 2 / 8
    assert report.aggregate["cui_f1"].value == 2 / 6
    assert report.aggregate["refs_covered"].value is None


def test_rocov2_without_targets_keeps_diagnostics_out_of_overlap(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path, [example()]))
    report = ROCOv2Scorer().score(dataset, {"ep": [
        {"turn_id": "t1", "decision": {"answer": {"caption": "one"}}},
    ]})
    assert report.aggregate["caption_token_f1"].den == 0
    assert report.aggregate["completion"].value == 0.5
    assert report.per_episode["ep"].metadata["target_present"] is False
    assert not any(turn.metadata["scored"] for turn in report.per_episode["ep"].turns)


def test_rocov2_import_run_eval(tmp_path, monkeypatch):
    out = tmp_path / "out"
    import_rocov2(source_fixture(tmp_path), out, ids=["ROCO_test_001"])
    assert validate_dataset(out) == []
    from ama.model import Model
    from tests.support.fakes import FakeModel, decision
    model = FakeModel(decision(answer={"caption": "CT chest axial view.",
                                       "cuis": ["C0040405", "C0000001"]},
                               citations=["image-ROCO_test_001"]))
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    runs = tmp_path / "runs"
    assert main(["run", str(out), "--model", "test-model", "--runs-root", str(runs)]) == 0
    run_dir = next(runs.iterdir())
    assert main(["eval", str(run_dir)]) == 0
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["scored"]["aggregate"]["caption_token_f1"]["value"] == 1
