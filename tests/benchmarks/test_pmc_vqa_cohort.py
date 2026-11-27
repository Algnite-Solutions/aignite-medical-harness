import json

import pytest

from ama.importers.pmc_vqa import import_pmc_vqa
from scripts.pmc_vqa import evaluate, export_subset, make_lock, read, verify_frozen
from tests.support.pmc_vqa import source_fixture


def test_selection_replays_and_partial_runs_cannot_publish(tmp_path, monkeypatch):
    raw, source_lock = source_fixture(tmp_path, [{}] * 205)
    monkeypatch.setattr("scripts.pmc_vqa.BENCH", tmp_path)
    source = tmp_path / "full"
    import_pmc_vqa(raw, source, source_lock=source_lock)
    audit = tmp_path / "visual-audit.json"
    excluded = "pmc-vqa-test-clean-000001"
    audit.write_text(json.dumps({"excluded": {excluded: "missing referenced panel"}}))
    lock = make_lock(source, audit)
    assert lock == make_lock(source, audit)
    ids = lock["episode_ids"]
    assert len(ids) == len(set(ids)) == 200
    assert excluded not in ids
    cohort = tmp_path / "cohort"
    export_subset(source, ids, cohort, name="pmc_vqa_test200", identity=lock)
    verify_frozen(cohort, lock)
    assert read(cohort / "dataset.json")["splits"]["test"] == ids

    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({
        "episode_ids": ids[:-1], "expected_turns": {e: ["t1"] for e in ids[:-1]},
        "termination": "completed", "dataset_dir": str(cohort)}))
    with pytest.raises(ValueError, match="coverage"):
        evaluate(run, lock)

    manifest = {"mode": "run", "episode_ids": ids, "expected_turns": {e: ["t1"] for e in ids},
                "termination": "completed", "dataset_dir": str(cohort), "max_calls": 1,
                "tools": None, "output_protocol": {"name": "different-prompt"}}
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="protocol"):
        evaluate(run, lock)

    target_file = cohort / "targets.jsonl"
    target_file.write_text(target_file.read_text().replace('"choice": "C"', '"choice": "D"', 1))
    with pytest.raises(ValueError, match="differs"):
        verify_frozen(cohort, lock)
