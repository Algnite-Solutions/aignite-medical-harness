import base64
import json

import pytest

from ama.data import load_dataset
from ama.importers.pmc_vqa import import_pmc_vqa
from ama.model import content, wire_messages
from ama.pmc_vqa_score import score_pmc_vqa
from ama.runner import render
from tests.support.pmc_vqa import source_fixture


def test_whole_figure_and_audited_visible_messages(tmp_path):
    raw, lock = source_fixture(tmp_path, [
        {},
        {"Choice A": "A: White [correct]"},
        {"Question": "What color is panel B? Answer: C"},
        {"Choice A": "A: Blue"},
        {"Choice B": "B: White", "Question": "Is panel B blue or green?"},
    ])
    out = tmp_path / "full"
    report = import_pmc_vqa(raw, out, source_lock=lock)
    assert report["source_rows"] == 5 and report["imported_questions"] == 2
    assert report["unique_images"] == report["unique_articles"] == 1
    assert report["audit"]["reason_counts"]["ambiguous_option_marker"] == 1
    assert report["audit"]["reason_counts"]["solution_in_question"] == 1
    assert report["audit"]["reason_counts"]["ambiguous_gold_option"] == 1
    assert report["audit"]["reason_counts"]["repeated_distractor"] == 1
    assert report["audit"]["reason_counts"]["reference_text_in_question"] == 1
    assert report["audit"]["excluded_input_columns"] == {
        "Answer": 5, "Answer_label": 5, "Caption": 5, "Explanation": 5}
    assert report["skipped"] == [f"pmc-vqa-test-clean-{i:06d}" for i in (2, 3, 4)]
    ds = load_dataset(out)
    assert not ds.targets
    assert ds.info.splits["test"] == [f"pmc-vqa-test-clean-{i:06d}" for i in (1, 5)]
    turn = ds.episodes[0].turns[0]
    image, question, options = turn.evidence
    assert question.text == "What color is panel B?"
    assert options.text == "A: White\nB: Red\nC: Blue\nD: Green"
    assert image.file.endswith(".png")
    # Exercise the same file -> MIME -> data URI boundary used by real vision requests.
    wire = wire_messages([{"role": "user", "content": content(render(turn, out))}])[0]["content"]
    uri = next(part["image_url"]["url"] for part in wire if part["type"] == "image_url")
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == (raw / "images/PMC123456_Fig1.jpg").read_bytes()
    assert all(word not in json.dumps(wire) for word in ["(Correct)", "Answer_label", "SECRET", "test fixture"])
    target = load_dataset(out, with_targets=True).targets[ds.episodes[0].id].turns["t1"]
    assert target["answer"] == {"choice": "C"} and target["reference_text"] == "Blue"
    assert json.loads((out / "provenance.jsonl").read_text().splitlines()[0])["pmcid"] == "PMC123456"


@pytest.mark.parametrize("name", ["raw/test_clean.csv", "raw/images/PMC123456_Fig1.jpg", "images.sha256", "article-licenses.json"])
def test_source_drift_rejects_partial_publish(tmp_path, name):
    raw, lock = source_fixture(tmp_path)
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError, match="checksum mismatch"):
        import_pmc_vqa(raw, tmp_path / "out", source_lock=lock)
    assert not (tmp_path / "out").exists()


def test_scoring_uses_all_expected_questions(tmp_path):
    raw, lock = source_fixture(tmp_path, [{}] * 7)
    out = tmp_path / "full"
    import_pmc_vqa(raw, out, source_lock=lock)
    ds = load_dataset(out, with_targets=True)
    ids = ds.info.splits["test"]
    def row(answer, termination="completed"):
        return [{"turn_id": "t1", "decision": {"answer": answer}, "termination": termination,
                 "output_validation": {"strict_compliance": True}}]
    decisions = dict(zip(ids, [row({"choice": "C"}), row("C"), row({"choice": "B"}),
                               row("The answer is C"), row({"choice": "C"}, "api_error"),
                               row(None, "invalid_decision")]))
    totals = score_pmc_vqa(ds, decisions)["aggregate"]
    assert totals["accuracy"]["num"] == 2
    assert totals["valid_answer_rate"]["num"] == 3
    assert totals["ama_format_rate"]["num"] == 2
    assert all(totals[key]["den"] == 7 for key in ("accuracy", "valid_answer_rate", "ama_format_rate"))
    assert totals["execution_failure_count"] == 2
    assert totals["termination_counts"] == {"api_error": 1, "completed": 4, "invalid_decision": 1, "not_executed": 1}
    with pytest.raises(ValueError, match="duplicate or unknown"):
        score_pmc_vqa(ds, {ids[0]: row("C") * 2})
    with pytest.raises(ValueError, match="unknown PMC-VQA"):
        score_pmc_vqa(ds, {"unknown": row("C")})
