from tests.support.rocov2 import source_fixture, write_csv
import csv
import json
from pathlib import Path

import pytest

from ama.cli import main
from ama.data import load_dataset, validate_dataset
from ama.importers.rocov2 import import_rocov2
from ama.scorer import score_rocov2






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
    result = score_rocov2(dataset, decisions)
    turn = result["per_episode"]["ROCO_test_001"]["turns"][0]
    assert turn["caption_token_precision"]["value"] == 1
    assert turn["caption_token_recall"]["value"] == 0.5
    assert turn["caption_token_f1"]["value"] == pytest.approx(2 / 3)
    assert turn["cui_f1"]["value"] == 1 and turn["refs_covered"] is True


def test_rocov2_scorer_treats_malformed_answer_as_empty(tmp_path):
    out = tmp_path / "out"
    import_rocov2(source_fixture(tmp_path), out, ids=["ROCO_test_001"])
    dataset = load_dataset(out, with_targets=True)
    decisions = {"ROCO_test_001": [{
        "turn_id": "t1", "termination": "completed", "model_calls": 1,
        "usage": "unknown", "duration_ms": 1,
        "decision": {"turn_id": "t1", "answer": "bad", "citations": []},
    }]}
    result = score_rocov2(dataset, decisions)
    assert result["aggregate"]["caption_token_f1"]["value"] == 0
    assert result["aggregate"]["cui_f1"]["value"] == 0


def test_rocov2_import_run_eval(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AMA_GROUNDING_SSH_HOST", raising=False)
    out = tmp_path / "out"
    import_rocov2(source_fixture(tmp_path), out, ids=["ROCO_test_001"])
    assert validate_dataset(out) == []
    from ama.evidence.transport import observe_request
    from ama.model import Model, wire_messages
    from tests.support.fakes import FakeModel

    class ImageModel(FakeModel):
        def complete(self, history, tools=None):
            observe_request("chat_completions", {"messages": wire_messages(history), "tools": tools or []})
            return super().complete(history, tools)

    evidence_id = "image-ROCO_test_001"
    model = ImageModel(json.dumps({
        "answer": {"value": {"caption": "CT chest axial view.", "cuis": ["C0040405", "C0000001"]},
                   "evidence_ids": [evidence_id]},
        "reasoning": [{"text": "The image shows an axial view of the chest.", "evidence_ids": [evidence_id]}],
    }))
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    runs = tmp_path / "runs"
    assert main(["run", str(out), "--model", "test-model", "--runs-root", str(runs)]) == 0
    run_dir = next(runs.iterdir())
    review = json.loads((run_dir / "grounding" / "review.json").read_bytes())
    assert review["review_status"] == "replay_only"
    assert [claim["part"] for claim in review["claims"]] == ["answer", "reasoning"]
    assert all(claim["confirmed_cited_ids"] == [evidence_id] for claim in review["claims"])
    assert main(["eval", str(run_dir)]) == 0
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["scored"]["aggregate"]["caption_token_f1"]["value"] == 1
