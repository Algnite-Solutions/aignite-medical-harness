"""Data-free contracts and opt-in, offline replay of real Grounding assessments."""
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from ama.cli import main
from ama.evaluation import AnswerEvaluation, ConfidenceEvaluation, GroundingEvaluation, LLMJudge
from ama.evaluation.base import BaseEvaluation
from ama.evaluation.dispatch import DIMENSIONS
from ama.evaluation.grounding import VERDICTS, build_statement_units, extract_evidence
from ama.evaluation.grounding.evaluation import PROTOCOL
from ama.evaluation.grounding.evidence import judge_payload
from ama.evaluation.grounding.judgments import CLAIM_TYPES, grounding_format, parse_grounding_units
from ama.evaluation.grounding.metrics import decision_metrics, trajectory_score
from ama.evaluation.schemas import EvaluationConfig, EvaluationResult, GroundingConfig
from ama.model import Model
from ama.trajectory import TrajectoryReader
from scripts.eval_grounding import run_grounding_eval


def test_registered_grounding_requires_a_judge():
    assert DIMENSIONS["grounding"] is GroundingEvaluation
    assert issubclass(GroundingEvaluation, BaseEvaluation)
    with pytest.raises(ValueError, match="missing judge_model"):
        LLMJudge.from_config(GroundingConfig(), Path("ama.json"), 60)


def test_packaged_protocol_and_separate_scales():
    grounding = GroundingEvaluation(judge=LLMJudge(None, prompt_key="grounding"))
    snapshot = grounding.snapshot()
    assert snapshot["protocol"] == PROTOCOL
    assert snapshot["max_retries"] == 0
    assert tuple(snapshot["scoring_policy"]) == VERDICTS
    assert set(VERDICTS).isdisjoint(LLMJudge(None).scoring_policy)
    assert all(key in snapshot["grading_prompt"] for key in ("facts", "skip_reason", "exam_ids", "image_only"))


def test_structured_output_preserves_inference_rubric():
    judge = LLMJudge(None, prompt_key="grounding")
    plain = GroundingEvaluation(judge=judge).snapshot()
    config = GroundingConfig(structured_output=True)
    structured = GroundingEvaluation(config, judge=LLMJudge(RecordedJudge(None), prompt_key="grounding"))
    snapshot = structured.snapshot()
    assert snapshot["structured_output"]
    assert snapshot["protocol"] == "received_atomic_v0"
    assert snapshot["prompt_sha256"] == plain["prompt_sha256"]
    assert snapshot["scoring_policy"] == plain["scoring_policy"]
    assert "comparative likelihood" in snapshot["grading_prompt"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class RecordedJudge:
    """Resolve a single reply by the hash of the exact system and user messages."""

    def __init__(self, root):
        self.root = root
        self.calls = []

    def complete(self, messages, *, response_format=None):
        payload = json.loads(messages[1]["content"])
        assert set(payload) == {"received_evidence", "statement_units", "submitted_decision"}
        digest = hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        path = self.root / "requests" / (digest + ".json")
        assert path.is_file(), "no frozen request for this exact prompt and trajectory"
        saved = load(path)
        assert saved["request_sha256"] == digest
        assert response_format is not None
        fmt = json.dumps(response_format, ensure_ascii=False, sort_keys=True).encode()
        assert hashlib.sha256(fmt).hexdigest() == saved["format_sha256"]
        self.calls.append(digest)
        return saved["content"]


@pytest.fixture(scope="module")
def archive():
    folder = os.environ.get("AMA_GROUNDING_REPLAY")
    if not folder:
        pytest.skip("requires an approved private replay archive")
    root = Path(folder)
    traces = []
    groups = load(root / "cohort.json")
    for spec in groups.values():
        run = Path(spec["path"])
        for filename, sha in spec["sha256"].items():
            assert hashlib.sha256((run / filename).read_bytes()).hexdigest() == sha
        selected = [t for t in TrajectoryReader(run) if t.episode_id in spec["episode_ids"]]
        assert [t.episode_id for t in selected] == spec["episode_ids"]
        traces.extend(selected)
    return root, groups, traces


@pytest.fixture(scope="module")
def replay(archive):
    root, _, traces = archive
    judge = RecordedJudge(root)
    evaluator = GroundingEvaluation(GroundingConfig(structured_output=True),
                                    judge=LLMJudge(judge, prompt_key="grounding"))
    rows = [row for trace in traces for row in evaluator.evaluate(trace)]
    assert len(judge.calls) == len(traces)
    assert judge.calls == [row.metadata["request_sha256"] for row in rows]
    assert len(set(judge.calls)) == len(judge.calls)
    return rows


def test_all_real_prefixes_exclude_future_results(archive):
    _, _, traces = archive
    images = earlier = 0
    for trace in traces:
        for turn in trace.turns:
            view = extract_evidence(trace, turn.observation_id, turn.turn_index, [])
            assert not view.error
            visible = trace.evidence_before(turn.turn_index)
            assert set(view.released_ids) == set(visible)
            prefix = trace.messages_before(turn.turn_index)
            assert [m["message_index"] for m in view.evidence] == [
                i for i, msg in enumerate(prefix) if msg["role"] in ("tool", "user")
            ]
            for index, entry in enumerate(view.evidence, 1):
                assert entry["id"] == f"M{index}"
                assert entry["message_index"] < turn.message_index
                assert all(entry["message_index"] in visible[k] for k in entry.get("evidence_ids", ()))
                if entry.get("call_turn") is not None:
                    assert entry["call_turn"] < turn.turn_index
                refs = entry.get("image_refs", [])
                assert len(refs) == entry.get("image_count", 0)
                for ref in refs:
                    assert set(ref) == {"message_index", "part_index", "source_ref", "evidence_ids"}
                    assert ref["message_index"] == entry["message_index"]
                    part = prefix[ref["message_index"]]["content"][ref["part_index"]]
                    assert part["type"] in {"image", "image_url", "input_image"}
                    if ref["source_ref"] is not None:
                        source = next(m for m in view.evidence if m["id"] == ref["source_ref"])
                        assert source["message_index"] <= ref["message_index"]
                        assert ref["evidence_ids"] == source.get("evidence_ids", [])
                images += len(refs)
            earlier += turn.turn_index < trace.turns[-1].turn_index
    assert images and earlier


def test_sentence_integrity_and_prompt_scope(archive):
    for trace in archive[2]:
        decision, = trace.decisions
        units, words = build_statement_units(decision.answer, decision.reasoning_summary)
        reasoning = [u["text"] for u in units if u["kind"] == "reasoning"]
        assert " ".join(reasoning) == " ".join(decision.reasoning_summary.split())
        assert [u["id"] for u in units] == list(range(1, len(units) + 1))
        if decision.answer:
            assert units[-1]["kind"] == "answer"
        assert words == sum(len(u["text"].split()) for u in units)
        view = extract_evidence(trace, decision.turn_id, trace.turns[-1].turn_index, decision.citations)
        body = judge_payload(decision, units, view)
        assert set(body["submitted_decision"]) == {"answer", "reasoning_summary"}
        assert body["received_evidence"] == view.evidence
        assert not any("image_url" in entry for entry in view.evidence)


def test_atomic_scores_and_missing_references(replay):
    compound = missing = 0
    for row in replay:
        if row.incomplete:
            continue
        units = row.metadata["units"]
        facts = [f for u in units for f in u["facts"] if f["verdict"] in VERDICTS]
        if not facts:
            assert row.score is None
            continue
        assert row.score == sum(f["verdict"] == "supported" for f in facts) / len(facts)
        assert row.metadata["trajectory_score"] == trajectory_score([row]) == row.score
        compound += sum(len(u["facts"]) > 1 for u in units)
        sources = {s["id"] for s in row.metadata["sources"]}
        for f in facts:
            assert f["reason"] and f["claim"]
            assert set(f["evidence_refs"]) <= sources
            expected = not f["evidence_refs"] and f["verdict"] != "unsupported"
            assert f["missing_evidence_ref"] == expected
            missing += expected
    assert compound
    assert GroundingEvaluation().summarize(replay)["missing_evidence_ref_rate"]["num"] == missing


def test_no_facts_have_no_score(replay):
    skipped = [u for r in replay for u in r.metadata["units"] if not u["facts"]]
    assert all(u["skip_reason"] for u in skipped)
    metrics = decision_metrics(skipped, sum(len(u["text"].split()) for u in skipped))
    assert metrics["fact_precision"] is None and metrics["sentence_pass_rate"] is None
    assert trajectory_score([]) is None


def test_unopened_and_empty_results_are_distinct(replay):
    exams = [e for r in replay for e in r.metadata["exams"]]
    assert all(e["name"] for e in exams)
    assert any(e["state"] == "not_available" and e["requests"] and not e["results"] for e in exams)
    unopened = [e for e in exams if e["state"] == "available_not_received"]
    assert unopened and all(e["listed_in"] and not e["results"] for e in unopened)
    for row in replay:
        by_id = {e["exam_id"]: e for e in row.metadata["exams"]}
        for unit in row.metadata["units"]:
            for f in unit["facts"]:
                for eid in f["exam_ids"]:
                    if eid in by_id:
                        assert f["fact_id"] in by_id[eid]["fact_ids"]
                        assert f["exam_states"][eid] == by_id[eid]["state"]


def test_schema_keeps_all_verdicts_and_enforces_coverage(archive):
    for trace in archive[2]:
        decision, = trace.decisions
        units, _ = build_statement_units(decision.answer, decision.reasoning_summary)
        view = extract_evidence(trace, decision.turn_id, trace.turns[-1].turn_index, decision.citations)
        fmt = grounding_format(units, view)["json_schema"]
        messages = [m["id"] for m in view.evidence]
        exams = {eid for m in view.evidence if m["source"] != "observation" for eid in m.get("evidence_ids", ())}
        verdicts = {"S", "U", "C"}
        if any(m.get("image_count") for m in view.evidence):
            verdicts.add("image_only")
        assert fmt["strict"] is True
        entries = fmt["schema"]["properties"]["units"]
        assert entries["minItems"] == entries["maxItems"] == len(units)
        for unit, item in zip(units, entries["prefixItems"], strict=True):
            choices = item["anyOf"]
            if unit["kind"] == "answer":
                assert {b["properties"]["answer_status"]["const"] for b in choices} == {
                    "duplicate", "novel", "non_medical",
                }
            for branch in choices:
                assert branch["properties"]["id"]["const"] == unit["id"]
                if unit["kind"] == "answer":
                    assert list(branch["properties"])[:3] == ["id", "comparison", "answer_status"]
                facts = branch["properties"]["facts"]
                if "const" in facts:
                    props = branch["properties"]
                    if unit["kind"] == "reasoning":
                        assert props["skip_reason"] == {"const": "non_medical"}
                    elif props["answer_status"]["const"] == "duplicate":
                        assert props["duplicate_of"]["minItems"] == 1
                        assert props["duplicate_of"]["items"]["enum"] == [u["id"] for u in units[:-1]]
                    assert facts["const"] == []
                    assert ("skip_reason" in branch["required"]) == (unit["kind"] == "reasoning")
                    continue
                assert facts["minItems"] == 1
                fields = facts["items"]["properties"]
                assert set(fields["verdict"]["enum"]) == verdicts
                assert fields["evidence_refs"]["items"]["enum"] == messages
                if exams:
                    assert set(fields["exam_ids"]["items"]["enum"]) == exams
                else:
                    assert fields["exam_ids"] == {"const": []}
                assert fields["claim_type"]["enum"] == list(CLAIM_TYPES)


def test_unreleased_exam_is_audited_without_changing_verdict(archive, replay):
    root, _, _ = archive
    for row in replay:
        unopened = [e["exam_id"] for e in row.metadata["exams"] if e["state"] == "available_not_received"]
        if not unopened or not row.metrics["scored_facts"]:
            continue
        raw = json.loads(load(root / "requests" / (row.metadata["request_sha256"] + ".json"))["content"])
        original = next(f for u in row.metadata["units"] for f in u["facts"])
        first = next(f for u in raw["units"] for f in u["facts"])
        first["exam_ids"].append(unopened[0])
        parsed = parse_grounding_units(json.dumps(raw), row.metadata["units"], row.metadata["sources"])
        fact = next(f for u in parsed for f in u["facts"])
        assert fact["verdict"] == original["verdict"]
        assert fact["exam_ids"] == original["exam_ids"]
        assert fact["unresolved_exam_ids"] == [unopened[0]]
        return
    pytest.fail("missing an unopened examination in the replay")


def test_grouped_results_can_support_multiple_claims(replay):
    shared = 0
    for row in replay:
        facts = [f for u in row.metadata["units"] for f in u["facts"]]
        assert all(not f["unresolved_exam_ids"] and not f["unresolved_refs"] for f in facts)
        for exam in row.metadata["exams"]:
            links = [f for f in facts if exam["exam_id"] in f["exam_ids"]]
            assert exam["fact_ids"] == [f["fact_id"] for f in links]
            shared += len(links) > 1
    assert shared


def test_duplicate_requires_previously_assessed_reasoning(archive, replay):
    root, _, _ = archive
    duplicates = [r for r in replay if r.metadata["units"][-1].get("answer_status") == "duplicate"]
    assert duplicates
    for row in duplicates:
        units = row.metadata["units"]
        assessed = {u["id"] for u in units[:-1] if u["facts"]}
        links = units[-1]["duplicate_of"]
        assert links and set(links) <= assessed
    row = next(r for r in duplicates if len(r.metadata["units"]) > 2)
    units, sources = row.metadata["units"], row.metadata["sources"]
    raw = json.loads(load(root / "requests" / (row.metadata["request_sha256"] + ".json"))["content"])
    answer = raw["units"][-1]
    link = answer["duplicate_of"][0]
    for invalid in (None, [], [answer["id"]], [link, answer["id"]], [True], [str(link)]):
        answer["duplicate_of"] = invalid
        with pytest.raises(ValueError, match="duplicate_of"):
            parse_grounding_units(json.dumps(raw), units, sources)

    # Remove just the referenced assessment, leaving other claims intact.
    answer["duplicate_of"] = [link]
    earlier = next(u for u in raw["units"] if u["id"] == link)
    earlier.update(facts=[], skip_reason="non_medical")
    with pytest.raises(ValueError, match="duplicate_of"):
        parse_grounding_units(json.dumps(raw), units, sources)
    earlier["skip_reason"] = answer["comparison"]
    with pytest.raises(ValueError, match="only non-medical"):
        parse_grounding_units(json.dumps(raw), units, sources)


def test_no_duplicate_option_for_answer_alone(archive):
    for trace in archive[2]:
        decision, = trace.decisions
        units, _ = build_statement_units(decision.answer, "")
        view = extract_evidence(trace, decision.turn_id, trace.turns[-1].turn_index, decision.citations)
        schema = grounding_format(units, view)["json_schema"]["schema"]
        answer, = schema["properties"]["units"]["prefixItems"]
        assert {b["properties"]["answer_status"]["const"] for b in answer["anyOf"]} == {
            "novel", "non_medical",
        }


def test_type_rates_and_unique_answers(replay):
    summary = GroundingEvaluation().summarize(replay)
    units = [u for row in replay for u in row.metadata["units"]]
    answers = [u for u in units if u["kind"] == "answer"]
    assert summary["duplicate_answers"] == sum(u["answer_status"] == "duplicate" for u in answers)
    assert all(bool(u["facts"]) == (u["answer_status"] == "novel") for u in answers)
    assert all(u["comparison"] and (u["facts"] or u["skip_reason"] == u["comparison"]) for u in answers)
    for kind in CLAIM_TYPES:
        counts = Counter(f["verdict"] for u in units for f in u["facts"] if f["claim_type"] == kind)
        assert counts == Counter(summary[kind + "_counts"])
        ratio = summary[kind + "_support_rate"]
        assert ratio["num"] == counts["supported"]
        assert ratio["den"] == sum(counts[v] for v in VERDICTS)
    assert sum(summary[k + "_support_rate"]["den"] for k in CLAIM_TYPES) == summary["fact_precision"]["den"]
    for row in replay:
        for kind in CLAIM_TYPES:
            counts = row.metrics[kind + "_counts"]
            n = sum(counts[v] for v in VERDICTS)
            assert row.metrics[kind + "_support_rate"] == (counts["supported"] / n if n else None)


def test_reject_inconsistent_claim_types_and_status(archive, replay):
    root, _, _ = archive
    row = next(r for r in replay if r.metadata["units"][-1]["kind"] == "answer" and r.metrics["scored_facts"])
    raw = json.loads(load(root / "requests" / (row.metadata["request_sha256"] + ".json"))["content"])
    units = row.metadata["units"]
    last = raw["units"][-1]
    status = last["answer_status"]
    last["answer_status"] = "duplicate" if last["facts"] else "novel"
    with pytest.raises(ValueError, match="answer_status"):
        parse_grounding_units(json.dumps(raw), units, row.metadata["sources"])
    last["answer_status"] = status
    next(f for u in raw["units"] for f in u["facts"]).pop("claim_type")
    with pytest.raises(ValueError, match="claim_type"):
        parse_grounding_units(json.dumps(raw), units, row.metadata["sources"])


def test_failures_and_denominators(replay):
    summary = GroundingEvaluation().summarize(replay)
    errors = Counter(r.metadata["judge_error"] for r in replay if r.incomplete)
    assert errors == summary["judge_error_counts"]
    assert all(r.score is None and not r.metadata["units"] for r in replay if r.incomplete)
    valid = [r for r in replay if r.score is not None]
    assert summary["coverage"]["den"] == len(replay)
    assert summary["coverage"]["num"] == len(valid) == summary["score"]["den"]
    assert summary["score"]["value"] == pytest.approx(sum(r.score for r in valid) / len(valid))
    assert summary["trajectory_pass_rate"]["num"] == sum(r.score == 1 for r in valid)
    assert summary["fact_precision"]["den"] == sum(r.metrics["scored_facts"] for r in valid)


def test_parallel_batch_and_joinable_tables(archive, replay, tmp_path):
    root, groups, _ = archive
    for spec in groups.values():
        out = run_grounding_eval(Path(spec["path"]), episode_ids=spec["episode_ids"],
                                 model_factory=lambda: RecordedJudge(root), structured_output=True,
                                 concurrency=3, out_root=tmp_path)
        actual = [EvaluationResult.model_validate(r) for r in lines(out / "results.jsonl")]
        expected = [r for r in replay if r.metadata["run_id"] == spec["run_id"] and r.episode_id in spec["episode_ids"]]
        assert [r.episode_id for r in actual] == spec["episode_ids"]
        assert [r.metrics for r in actual] == [r.metrics for r in expected]
        status = "incomplete" if any(row.incomplete for row in expected) else "completed"
        assert load(out / "metrics.json")["status"] == status
        facts, exams = lines(out / "facts.jsonl"), lines(out / "exams.jsonl")
        assert len(facts) == sum(len(u["facts"]) for r in expected for u in r.metadata["units"])
        assert len(exams) == sum(len(r.metadata["exams"]) for r in expected)
        assert [f["unit_kind"] for f in facts] == [
            u["kind"] for r in expected for u in r.metadata["units"] for _ in u["facts"]
        ]
        assert all([s["id"] for s in f["sources"]] == f["evidence_refs"] for f in facts)
        assert all(e["run_id"] == spec["run_id"] and e["episode_id"] in spec["episode_ids"] for e in exams)
        assert all(f["acquisition_states"] for f in facts)


def test_cli_against_saved_trajectories(archive, tmp_path, monkeypatch):
    root, groups, traces = archive
    first = next(iter(groups.values()))
    # Redirect output away from the original NAS directory. Restrict the reader
    # to recorded trajectories from that manifest. No labels or dataset needed.
    (tmp_path / "manifest.json").write_bytes((Path(first["path"]) / "manifest.json").read_bytes())
    cfg_grounding = GroundingConfig(enabled=True, judge_model="dgx-qwen36-judge", structured_output=True)
    config = EvaluationConfig(grounding=cfg_grounding)
    cfg = tmp_path / "evaluation.json"
    cfg.write_text(config.model_dump_json(), encoding="utf-8")
    subset = traces[:len(first["episode_ids"])]
    monkeypatch.setattr(TrajectoryReader, "read", lambda self: subset)
    judge = RecordedJudge(root)
    monkeypatch.setattr(Model, "from_config", lambda *args, **kwargs: judge)
    assert main(["eval", str(tmp_path), "--dimension", "grounding", "--eval-config", str(cfg)]) == 0
    out, = (tmp_path / "evaluations").iterdir()
    assert len(judge.calls) == len(subset) == len(lines(out / "results.jsonl"))
    assert load(out / "metrics.json")["dimensions"]["grounding"]["status"] == "completed"


def test_neighbor_dimensions_on_real_records(archive):
    _, groups, traces = archive
    with pytest.raises(NotImplementedError):
        ConfidenceEvaluation().evaluate(traces[0])
    for spec in groups.values():
        files = sorted((Path(spec["path"]) / "evaluations").glob("*/results.jsonl"))
        for path in files:
            data = lines(path)
            if data and data[0]["dimension"] == "answer":
                saved = [EvaluationResult.model_validate(r) for r in data if r["episode_id"] in spec["episode_ids"]]
                metrics = AnswerEvaluation({}, judge=LLMJudge(None)).summarize(saved)
                assert metrics["expected"] == len(spec["episode_ids"])
                assert metrics["strict_accuracy"]["num"] == sum(r.score == 1 for r in saved)
                break
        else:
            pytest.fail("no archived Answer assessment for this group")


def test_constrained_first_pass_on_matching_recordings(archive, replay):
    root, _, traces = archive
    assert len(replay) == len(traces)
    for trace, row in zip(traces, replay, strict=True):
        name = row.metadata["request_sha256"] + ".json"
        recorded = load(root / "requests" / name)
        assert recorded["episode_id"] == trace.episode_id == row.episode_id
        assert recorded["format_sha256"] == row.metadata["format_sha256"]
        assert recorded["response_metadata"]["finish_reason"] == "stop"
        assert not row.incomplete
        assert row.metrics["input_sentences"] == len(row.metadata["units"])
        assert all(u["facts"] or u["skip_reason"] for u in row.metadata["units"])
    metrics = GroundingEvaluation().summarize(replay)
    assert metrics["judge_parse_rate"]["num"] == metrics["judge_parse_rate"]["den"] == len(traces)
