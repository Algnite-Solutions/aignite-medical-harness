"""Regression cases from the frozen-run audit, using synthetic reports only."""
import json
import os
import sys
from types import ModuleType

import pytest

from ama.cxr_evaluation import evaluate_runs
from ama import cxr_evaluation
from ama.cxr_report import score_mimic_cxr_report
from ama.cxr_report_v2 import assertion_metrics, extract_assertions, score_mimic_cxr_report_v2
from tests.benchmarks.test_cxr_report import REPORT, NO_LABEL_REPORT, decisions, fixture


def test_empty_labels_do_not_earn_perfect_observation_credit(tmp_path):
    ds = fixture(tmp_path, references=(NO_LABEL_REPORT,))
    rows = decisions(ds, [NO_LABEL_REPORT])
    assert score_mimic_cxr_report(ds, rows)["aggregate"]["mean_observation_f1"] == 1
    new = score_mimic_cxr_report_v2(ds, rows)
    assert new["aggregate"]["mean_assertion_f1"] == 0
    assert new["aggregate"]["valid_double_empty_cases"] == 1
    assert new["aggregate"]["case_mean_score"] == 0.3  # Lexical identity is separate.
    assert assertion_metrics("No cardiomegaly.", "No cardiomegaly.")["f1"] == 1
    assert assertion_metrics("No cardiomegaly.", "Cardiomegaly is present.")["f1"] == 0


def test_negation_is_local_and_preserves_distinct_assertions():
    assert extract_assertions("No cardiomegaly. No adenopathy.") == {
        ("cardiomegaly", "absent"), ("adenopathy_or_mass", "absent")}
    assert extract_assertions("No pneumothorax, but a small pleural effusion is present.") == {
        ("pneumothorax", "absent"), ("pleural_effusion", "present")}
    assert extract_assertions("No left pleural effusion. A right pleural effusion is present.") == {
        ("pleural_effusion", "absent"), ("pleural_effusion", "present")}
    assert extract_assertions("No pleural effusion or pneumothorax. Mild basilar atelectasis is present.") == {
        ("pleural_effusion", "absent"), ("pneumothorax", "absent"), ("atelectasis", "present")}


def test_uncertainty_and_pseudo_negation_do_not_become_absence():
    assert extract_assertions("Cannot exclude pneumonia.") == {("consolidation", "uncertain")}
    assert extract_assertions("Pleural effusion cannot be excluded.") == {("pleural_effusion", "uncertain")}
    assert extract_assertions("No interval change in cardiomegaly.") == {("cardiomegaly", "present")}
    assert extract_assertions("No pleural effusion, edema or pneumothorax.") == {
        ("pleural_effusion", "absent"), ("pulmonary_edema", "absent"), ("pneumothorax", "absent")}


def test_unicode_punctuation_and_strict_ama_are_independent(tmp_path):
    text = "The lungs are clear - no pleural effusion or pneumothorax is identified."
    ds = fixture(tmp_path, references=(text, text))
    rows = decisions(ds, [text, text.replace("-", "–")])
    rows["case-0"][0]["output_validation"] = {"strict_compliance": True}
    rows["case-1"][0]["output_validation"] = {"strict_compliance": False}
    v1 = score_mimic_cxr_report(ds, rows)
    v2 = score_mimic_cxr_report_v2(ds, rows)
    assert v1["aggregate"]["valid_reports"] == 1
    assert v2["aggregate"]["valid_reports"] == 2
    assert v2["aggregate"]["case_mean_score"] == 1
    rows["case-1"][0]["decision"]["answer"]["findings"] += "\x00"
    assert score_mimic_cxr_report_v2(ds, rows)["aggregate"]["valid_reports"] == 1
    rows.pop("case-1")
    result = score_mimic_cxr_report_v2(ds, rows)
    assert result["aggregate"]["cases_total"] == 2
    assert result["aggregate"]["case_mean_score"] == 0.5


def saved_run(tmp_path):
    ds = fixture(tmp_path, references=(REPORT,))
    run = tmp_path / "run"
    run.mkdir()
    rows = decisions(ds, [REPORT])
    (run / "manifest.json").write_text(json.dumps({"mode": "run", "model": "synthetic",
        "run_id": "run", "dataset_dir": str(tmp_path / "data"),
        "episode_ids": ["case-0"], "expected_turns": {"case-0": ["t1"]}}))
    (run / "decisions.jsonl").write_text(json.dumps(rows["case-0"][0]) + "\n")
    (run / "metrics.json").write_text(json.dumps({"scored": score_mimic_cxr_report(ds, rows)}))
    return run


def test_offline_replay_preserves_sources_and_rejects_overwrites(tmp_path):
    run = saved_run(tmp_path)
    originals = {p: p.read_bytes() for p in run.iterdir()}
    result = evaluate_runs([run], tmp_path / "new-scores")
    assert result["models"][0]["v1_replay_matches_saved"] is True
    assert result["models"][0]["green"] == {"status": "not_requested"}
    assert all(p.read_bytes() == data for p, data in originals.items())
    with pytest.raises(ValueError, match="new directory"):
        evaluate_runs([run], tmp_path / "new-scores")
    with (run / "decisions.jsonl").open("a") as stream:
        stream.write(originals[run / "decisions.jsonl"].decode())
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_runs([run], tmp_path / "rejected")
    assert not (tmp_path / "rejected").exists()


def test_missing_reference_aborts_instead_of_implying_normality(tmp_path):
    ds = fixture(tmp_path, references=(REPORT,))
    ds.targets["case-0"].turns["t1"]["answer"]["findings"] = ""
    with pytest.raises(ValueError, match="missing reference"):
        score_mimic_cxr_report_v2(ds, decisions(ds, [REPORT]))


def test_green_adapter_keeps_denominator_and_rejects_judge_failure(tmp_path, monkeypatch):
    # Adapter contract only, NOT real GREEN inference or clinical validity.
    ds = fixture(tmp_path)
    rows = decisions(ds, [REPORT, "Too short."])
    model = tmp_path / "checkpoint"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"synthetic weights")
    monkeypatch.setattr(cxr_evaluation, "version", lambda _: "0.0.13")
    analysis = "[Clinically Significant Errors]:\nNo errors.\n\n[Matched Findings]:\n1. Clear lungs."
    calls = []

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "synthetic prompt"

        def __call__(self, *args, **kwargs):
            return {"input_ids": [1, 2, 3]}

    class Frame(dict):
        def to_json(self, path, **kwargs):
            path.write_text(json.dumps(self))

    class FakeGreen:
        tokenizer = Tokenizer()

        def __init__(self, *args, **kwargs):
            assert os.environ["HF_HUB_OFFLINE"] == "1"

        def __call__(self, refs, hyps):
            calls.append((refs, hyps))
            return None, None, [0.8], None, Frame(green_analysis=[analysis])

    package = ModuleType("green_score")
    package.GREEN = FakeGreen
    utils = ModuleType("green_score.utils")
    utils.make_prompt = lambda ref, hyp: ref + hyp
    monkeypatch.setitem(sys.modules, "green_score", package)
    monkeypatch.setitem(sys.modules, "green_score.utils", utils)
    monkeypatch.setenv("HF_HUB_OFFLINE", "previous-value")
    result = cxr_evaluation.score_green(ds, rows, model_dir=model, output_dir=tmp_path)
    assert calls == [([REPORT], [REPORT])]
    assert result["aggregate"] == {"cases_total": 2, "valid_reports": 1, "mean_green": 0.4}
    assert [r["score"] for r in result["per_case"]] == [0.8, 0.0]
    assert "model.safetensors" in result["protocol"]["checkpoint_sha256"]
    assert os.environ["HF_HUB_OFFLINE"] == "previous-value"
    # Real official RadPhi2 output omits zero-count categories: this is valid.
    cxr_evaluation.validate_green_analysis(
        "[Clinically Significant Errors]:\n"
        "(a) False report of a finding in the candidate: 2. Effusion; consolidation.\n"
        "(d) Misassessment of the severity of a finding: 1. Enlarged silhouette.\n\n"
        "[Matched Findings]:\nNo matched findings were found.")
    analysis = "[Clinically Significant Errors]:\nNonsense\n\n[Matched Findings]:\n1. Clear lungs."
    with pytest.raises(ValueError, match="malformed error counts"):
        cxr_evaluation.score_green(ds, rows, model_dir=model, output_dir=tmp_path)
    assert "Nonsense" in (tmp_path / "green-analysis.raw.json").read_text()


def test_v2_registered_scorer_accepts_standard_history_argument(tmp_path):
    from ama.scorer import REGISTRY
    ds = fixture(tmp_path, references=(REPORT,))
    rows = decisions(ds, [REPORT])
    assert REGISTRY["mimic_cxr_assertion_v2"](ds, rows, histories={}) == score_mimic_cxr_report_v2(ds, rows)
