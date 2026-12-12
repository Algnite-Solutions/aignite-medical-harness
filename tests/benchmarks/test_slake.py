"""Synthetic source conversion, native runtime isolation, and batch recovery."""
import io
import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from ama.data import load_dataset, validate_dataset
from ama.evaluation import OpenQAScorer, RateMetric
from ama.importers.slake import REPOSITORY, REVISION, digest, import_slake, write_json
from ama.model import ModelError
from ama.runner import execute
from ama.slake_prompt import SLAKE_STRING_ANSWER_PROMPT
from scripts import slake


def source(tmp_path, mutate=None):
    raw = tmp_path / "raw"
    raw.mkdir(parents=True)
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buf, "PNG")
    with zipfile.ZipFile(raw / "imgs.zip", "w") as z:
        z.writestr("imgs/xmlab1/source.jpg", buf.getvalue())
    for index, split in enumerate(("train", "validation", "test")):
        rows = [{"qid": index * 1000 + i, "q_lang": "en", "question": f"Question {i}?",
            "img_name": "xmlab1/source.jpg", "answer": "REFERENCE_MARKER" if i < 70 else "left lung",
            "answer_type": "OPEN" if i < 70 else "CLOSED", "modality": "CT"} for i in range(120)]
        rows.append({"qid": index * 1000 + 120, "q_lang": "zh"})
        if mutate:
            mutate(split, rows)
        write_json(raw / f"{split}.json", rows)
    lock = tmp_path / "source.lock.json"
    write_json(lock, {"repository": REPOSITORY, "revision": REVISION,
        "files": [{"path": name, "size": (raw / name).stat().st_size, "sha256": digest(raw / name)}
            for name in ("imgs.zip", "train.json", "validation.json", "test.json")]})
    return raw, lock


@pytest.fixture
def dataset(tmp_path):
    raw, lock = source(tmp_path)
    out = tmp_path / "slake-task"
    import_slake(raw, out, source_lock=lock)
    return out


def short_lock(dataset, tmp_path, n=2):
    ids = load_dataset(dataset).info.splits["test"][:n]
    path, evaluation = tmp_path / "public.lock.json", tmp_path / "evaluation.lock.json"
    write_json(path, {"episode_ids": ids, "public_identity": slake.public_identity(dataset, ids),
        "decision_prompt_sha256": hashlib.sha256(SLAKE_STRING_ANSWER_PROMPT.encode()).hexdigest()})
    write_json(evaluation, slake.evaluation_identity(dataset, ids))
    return path, evaluation


class FakeModel:
    name = "fake"
    config = {"model": "synthetic", "temperature": 0, "max_tokens": 8192}
    timeout = 300
    last_usage = None

    def __init__(self, outcomes=()):
        self.outcomes = list(outcomes)
        self.histories = []

    def complete(self, history, tools=None):
        self.histories.append(json.dumps(history))
        outcome = self.outcomes.pop(0) if self.outcomes else "wrong"
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome == "invalid":
            return {"role": "assistant", "content": "{}"}
        return {"role": "assistant", "content": json.dumps({"turn_id": "t1", "answer": outcome,
            "citations": ["image"], "reasoning_summary": "The supplied image supports this answer."})}


def fake_runtime(monkeypatch, outcomes=()):
    model = FakeModel(outcomes)
    monkeypatch.setattr(slake.Model, "from_config", lambda *a, **kw: model)
    monkeypatch.setattr(slake.time, "sleep", lambda *a: None)
    return model


def test_import_preserves_order_and_isolates_references(dataset):
    ds = load_dataset(dataset, with_targets=True)
    assert validate_dataset(dataset) == []
    assert {k: len(v) for k, v in ds.info.splits.items()} == {"train": 120, "validation": 120, "test": 120}
    assert ds.info.splits["test"][0] == "slake-test-002000"
    assert ds.targets["slake-test-002070"].turns["t1"]["answer"] == "left lung"
    assert "REFERENCE_MARKER" not in (dataset / "episodes.jsonl").read_text(encoding="utf-8")
    assert len(list((dataset / "artifacts/images").iterdir())) == 1


@pytest.mark.parametrize("case", ["duplicate", "unsafe", "missing"])
def test_bad_source_rejected(tmp_path, case):
    def mutate(split, rows):
        if split == "test":
            if case == "duplicate":
                rows[1]["qid"] = rows[0]["qid"]
            else:
                rows[0]["img_name"] = "../outside.jpg" if case == "unsafe" else "missing.jpg"
    raw, lock = source(tmp_path, mutate)
    with pytest.raises(ValueError, match="duplicate|unsafe|missing"):
        import_slake(raw, tmp_path / "out", source_lock=lock)
    assert not (tmp_path / "out").exists()


def test_source_checksum_and_no_overwrite(tmp_path, dataset):
    raw, lock = source(tmp_path / "another")
    with pytest.raises(FileExistsError):
        import_slake(raw, dataset, source_lock=lock)
    (raw / "test.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="source"):
        import_slake(raw, tmp_path / "other", source_lock=lock)


def test_empty_training_reference_is_explicit(tmp_path):
    raw, lock = source(tmp_path, lambda split, rows: rows[0].update(answer="") if split == "train" else None)
    out = tmp_path / "out"
    report = import_slake(raw, out, source_lock=lock)
    assert report["missing_reference_ids"] == ["slake-train-000000"]
    ds = load_dataset(out, with_targets=True)
    ds.episodes = [ds.episode("slake-train-000000")]
    with pytest.raises(ValueError, match="target"):
        OpenQAScorer().score(ds, {})


def test_closed_is_not_restricted_to_yes_no_and_failures_count(dataset):
    ds = load_dataset(dataset, with_targets=True)
    ds.episodes = [ds.episode("slake-test-002070"), ds.episode("slake-test-002071"), ds.episode("slake-test-002000")]
    rows = {"slake-test-002070": [{"turn_id": "t1", "decision": {"answer": "LEFT LUNG!"}, "termination": "completed"}],
        "slake-test-002000": [{"turn_id": "t1", "decision": {"answer": "REFERENCE MARKER"}, "termination": "completed"}]}
    aggregate = OpenQAScorer().score(ds, rows).aggregate
    assert aggregate["exact_match"] == RateMetric(num=1, den=3)
    assert aggregate["valid_answer_rate"] == RateMetric(num=2, den=3)


def test_prepare_is_deterministic_and_does_not_change_lock(dataset, tmp_path):
    lock, ev = short_lock(dataset, tmp_path)
    first = slake.prepare(dataset, lock, ev)
    assert first == slake.prepare(dataset, lock, ev)
    assert slake.read(ev)["answer_types"] == {"OPEN": 2}
    assert len(first["episode_ids"]) == 2
    assert first["episode_ids"] == [eid for eid in load_dataset(dataset).info.splits["test"] if eid in first["episode_ids"]]


def test_shared_scorer_histories_do_not_change_final_answer_scores(dataset):
    from ama.scorer import REGISTRY

    ds = load_dataset(dataset, with_targets=True)
    ids = ["slake-test-002070", "slake-test-002071", "slake-test-002072"]
    ds.episodes = [ds.episode(eid) for eid in ids]
    rows = {
        ids[0]: [{"turn_id": "t1", "decision": {"answer": "left lung"}, "termination": "completed"}],
        ids[1]: [{"turn_id": "t1", "decision": {"answer": "wrong", "reasoning_summary": "left lung"},
                  "termination": "completed"}],
    }
    histories = {eid: [{"role": "assistant", "content": "left lung"}] for eid in ids}
    expected = OpenQAScorer().score(ds, rows)
    assert expected.aggregate["exact_match"].value == 1 / 3
    assert REGISTRY["open_qa"].score(ds, rows, histories=None) == expected
    assert REGISTRY["open_qa"].score(ds, rows, histories=histories) == expected


def test_run_without_targets_or_eval_rules_and_audited_requests(dataset, tmp_path, monkeypatch):
    lock, _ = short_lock(dataset, tmp_path)
    (dataset / "targets.jsonl").unlink()
    (dataset / "eval.json").unlink()
    original = Path.open
    def guarded(path, *args, **kwargs):
        assert path.name not in {"targets.jsonl", "eval.json", "provenance.jsonl"}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded)
    model = fake_runtime(monkeypatch)
    root = tmp_path / "runs"
    slake.run(dataset, lock, root, Path("unused"), "fake")
    slake.run(dataset, lock, root, Path("unused"), "fake")
    assert len(model.histories) == 2
    assert all("REFERENCE_MARKER" not in h for h in model.histories)


def test_smoke_reads_only_public_inputs(dataset, tmp_path, monkeypatch):
    lock, _ = short_lock(dataset, tmp_path)
    (dataset / "targets.jsonl").unlink()
    (dataset / "eval.json").unlink()
    model = fake_runtime(monkeypatch)
    slake.smoke(dataset, lock, tmp_path / "runs", Path("unused"), "fake")
    assert len(model.histories) == 1


def test_string_answer_prompt_is_frozen(dataset, tmp_path):
    eid = load_dataset(dataset).info.splits["validation"][0]
    string_answer = execute(dataset, FakeModel(["no"]), episode_ids=[eid],
                            runs_root=tmp_path / "string", max_calls=1,
                            decision_prompt=SLAKE_STRING_ANSWER_PROMPT, output_contract_version=2)
    string_system = json.loads((string_answer / "messages.json").read_text(encoding="utf-8"))[eid][0]["content"]
    assert hashlib.sha256(SLAKE_STRING_ANSWER_PROMPT.encode()).hexdigest() == "9ab901d362d4e03afb44834421f9096ec497a0cd6ae7ecc3fc08ccc8b15c5a4f"
    assert string_system.endswith(SLAKE_STRING_ANSWER_PROMPT)
    assert '"answer": {}' not in string_system


def test_optimized_run_and_compare(dataset, tmp_path, monkeypatch):
    lock, evaluation = short_lock(dataset, tmp_path)
    model = fake_runtime(monkeypatch, ["REFERENCE_MARKER", "REFERENCE_MARKER"])
    root = tmp_path / "runs"
    slake.run(dataset, lock, root, Path("unused"), "fake")
    protocol = slake.read(root / "fake" / "protocol.json")
    assert protocol["decision_prompt_sha256"]
    assert all('"answer": "short answer"' in json.loads(h)[0]["content"] for h in model.histories)
    result = slake.compare(dataset, lock, evaluation, root, ["fake"], tmp_path / "result.json")
    assert result["runs"][0]["aggregate"]["exact_match"]["value"] == 1.0


@pytest.mark.parametrize("name", ["instructions.txt", "episodes.jsonl", "artifacts/images"])
def test_public_changes_block_requests(dataset, tmp_path, monkeypatch, name):
    lock, _ = short_lock(dataset, tmp_path)
    path = dataset / name
    if path.is_dir():
        path = next(path.iterdir())
    path.write_bytes(path.read_bytes() + b"changed")
    model = fake_runtime(monkeypatch)
    with pytest.raises((ValueError, json.JSONDecodeError)):
        slake.run(dataset, lock, tmp_path / "runs", Path("unused"), "fake")
    assert not model.histories


def test_ctrl_c_stops_batch_resume_requires_ack(dataset, tmp_path, monkeypatch):
    lock, ev = short_lock(dataset, tmp_path)
    model = fake_runtime(monkeypatch, [KeyboardInterrupt()])
    root = tmp_path / "runs"
    with pytest.raises(KeyboardInterrupt):
        slake.run(dataset, lock, root, Path("unused"), "fake")
    assert len(model.histories) == 1
    assert not (root / "fake" / "002-slake-test-002001").exists()
    before = {str(p): digest(p) for p in (root / "fake" / "001-slake-test-002000").rglob("*") if p.is_file()}
    with pytest.raises(RuntimeError, match="acknowledge"):
        slake.run(dataset, lock, root, Path("unused"), "fake")
    assert len(model.histories) == 1
    partial = slake.compare(dataset, lock, ev, root, ["fake"], tmp_path / "partial.json", allow_partial=True)
    assert partial["runs"][0]["termination_counts"] == {"interrupted": 1, "not_executed": 1}
    slake.run(dataset, lock, root, Path("unused"), "fake", acknowledge_interrupted=True)
    assert len(model.histories) == 2
    assert before == {str(p): digest(p) for p in (root / "fake" / "001-slake-test-002000").rglob("*") if p.is_file()}


@pytest.mark.parametrize("outcomes,calls", [
    ([ModelError("model endpoint returned HTTP 429"), "wrong"], 3),
    ([ModelError("model endpoint returned HTTP 503")] * 3, 4),
    (["invalid", ""], 2),
    (["wrong", "wrong"], 2),
])
def test_retry_freezes_received_answers(dataset, tmp_path, monkeypatch, outcomes, calls):
    lock, ev = short_lock(dataset, tmp_path)
    model = fake_runtime(monkeypatch, outcomes)
    root = tmp_path / "runs"
    slake.run(dataset, lock, root, Path("unused"), "fake")
    slake.run(dataset, lock, root, Path("unused"), "fake")
    assert len(model.histories) == calls
    a = slake.compare(dataset, lock, ev, root, ["fake"], tmp_path / "summary.json")
    assert a["runs"][0]["aggregate"]["exact_match"]["den"] == 2


def test_configuration_error_stops_batch(dataset, tmp_path, monkeypatch):
    lock, _ = short_lock(dataset, tmp_path)
    model = fake_runtime(monkeypatch, [ModelError("model endpoint returned HTTP 401")])
    with pytest.raises(RuntimeError, match="configuration"):
        slake.run(dataset, lock, tmp_path / "runs", Path("unused"), "fake")
    assert len(model.histories) == 1


@pytest.mark.parametrize("change", ["missing", "tamper", "mapping", "rules"])
def test_eval_rejects_reference_changes(dataset, tmp_path, change):
    lock, ev = short_lock(dataset, tmp_path)
    target = dataset / "targets.jsonl"
    if change == "missing":
        target.unlink()
    elif change == "rules":
        write_json(dataset / "eval.json", {"scorer": "unscored"})
    else:
        rows = slake.lines(target)
        if change == "mapping":
            rows[0]["turns"]["t1"]["answer_type"] = "CLOSED"
        else:
            rows[0]["turns"]["t1"]["answer"] = "changed"
        target.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises((ValueError, KeyError, FileNotFoundError)):
        slake.compare(dataset, lock, ev, tmp_path / "runs", ["fake"], tmp_path / "out.json")
