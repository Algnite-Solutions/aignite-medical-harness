"""Regression coverage for independent Grounding replay and scoring."""

import json

import pytest

from ama.cli import main
from ama.evidence.lookup import Resolver
from ama.process_eval.grounding import evaluate
from ama.process_eval.grounding_replay import Evidence, _turn_context
from ama.process_eval.grounding_review import parse_support
from ama.process_eval.judge import JudgeOutputError
from ama.runner import execute
from tests.support.fakes import FakeModel


def _dataset(tmp_path):
    dataset = tmp_path / "vqa"
    dataset.mkdir()
    (dataset / "dataset.json").write_text(json.dumps({
        "schema": "ama-dataset", "name": "synthetic-vqa", "splits": {"test": ["case"]},
    }), encoding="utf-8")
    (dataset / "instructions.txt").write_text("Give a short answer.", encoding="utf-8")
    turns = [
        {"id": "t1", "observation": "Is pleural fluid visible?", "evidence": [
            {"id": "source", "type": "text", "text": "Pleural fluid is visible."}]},
        {"id": "t2", "observation": "Which side shows fluid?", "evidence": [
            {"id": "later", "type": "text", "text": "Fluid is on the right."}]},
    ]
    (dataset / "episodes.jsonl").write_text(json.dumps({"id": "case", "turns": turns}) + "\n", encoding="utf-8")
    return dataset


def _reply(answer, evidence_ids):
    return json.dumps({"answer": {"value": answer, "evidence_ids": evidence_ids},
                       "reasoning": [{"text": "I will stop here.", "evidence_ids": []}]})


class GroundingTestJudge(FakeModel):
    def complete(self, history, tools=None):
        system = history[0]["content"]
        shown = json.loads(history[1]["content"][0]["text"])
        if "Decide whether" in system:
            answer = {"needs_evidence": "No" if shown["assertion"].startswith("I will") else "Yes"}
        else:
            evidence = shown["evidence"]
            wanted = "source" if shown["task"] == "Is pleural fluid visible?" else "later"
            item = next((item for item in evidence if item["evidence_id"] == wanted), None)
            answer = {"support": "full" if item else "none", "contradicts_key_fact": False,
                      "locations": [{"evidence_id": wanted, "relation": "supports",
                                     "quote": item["text"]}] if item else []}
        self.requests.append(history)
        return {"role": "assistant", "content": json.dumps(answer)}


def test_main_only_replay_preserves_turn_and_distinguishes_uncited(tmp_path):
    run = execute(_dataset(tmp_path), FakeModel(_reply("yes", []), _reply("right", ["later"])),
                  runs_root=tmp_path / "runs", grounding=True)
    resolver = Resolver(run)
    answers = [item for item in resolver.claims("case")["claims"] if item.get("part") == "answer"]
    assert len(answers) == 2
    assert resolver.lookup("case", answers[0]["claim_id"])["references"] == []
    received = resolver.received("case", answers[0]["claim_id"])
    assert [item["evidence_id"] for item in received["references"]] == ["source"]
    result = evaluate(run, model=GroundingTestJudge(), capture=True)
    first, second = [row for row in result["claims"] if row["part"] == "answer"]
    assert first["role_outcome"] == "uncited_output"
    assert first["citation_score"] == 0
    assert first["error_origin"] == "main"
    assert second["task"] == "Which side shows fluid?"
    assert second["role_outcome"] == "pass"
    assert second["citation_score"] == 1
    assert result["aggregate"]["role_mistake_rate"] == {
        "main": {"errors": 1, "eligible": 2, "value": 0.5},
        "sub": {"errors": 0, "eligible": 0, "value": None},
    }
    assert result["aggregate"]["global_citation_recall"] == {"units": 4, "points": 3, "value": 0.75}
    output = tmp_path / "replay.json"
    assert main(["grounding-eval", str(run), "--episode", "case", "--out", str(output)]) == 0
    assert json.loads(output.read_bytes())["judge"] is None


def test_replay_extracts_question_and_options_for_the_current_turn():
    messages = [{"role": "user", "content": [{"type": "input_text", "text": part} for part in (
        "Turn: t1", "Evidence: image (image)", "Evidence: question (text)", "What does the figure show?",
        "Evidence: options (text)", "A: Pleural fluid\nB: Clear lungs",
        "Currently citeable evidence IDs: []")]}]
    assert _turn_context(messages, "t1") == "What does the figure show?\nA: Pleural fluid\nB: Clear lungs"
    assert _turn_context(messages, "t2") == ""


def test_support_localizes_quotes_to_evidence_and_keeps_partial_contradiction():
    evidence = Evidence({}, {"evidence_id": "report", "kind": "text",
                             "text": "Pleural fluid is visible. It is on the right."})
    response = {"support": "partial", "contradicts_key_fact": True, "locations": [
        {"evidence_id": "report", "relation": "supports", "quote": "Pleural fluid is visible."},
        {"evidence_id": "report", "relation": "contradicts", "quote": "It is on the right."},
    ]}
    assert parse_support(json.dumps(response), [evidence]) == response
    response["locations"][1]["quote"] = "It is on the left."
    with pytest.raises(JudgeOutputError, match="location does not match shown evidence"):
        parse_support(json.dumps(response), [evidence])


def test_grounding_options_cannot_silently_drop_the_ledger(tmp_path):
    with pytest.raises(ValueError, match="--grounding requires serial"):
        execute(tmp_path, FakeModel(), grounding=True, concurrency=2)



class PlainToolModel(FakeModel):
    def complete(self, history, tools=None):
        from tests.support.fakes import call, calls

        tool_result = next((message for message in history if message["role"] == "tool"), None)
        if tool_result is None:
            return calls(call(name="compute_mean", arguments="{}"))
        _, marker, evidence = tool_result["content"].rpartition("\nCiteable evidence IDs: ")
        return {"role": "assistant", "content": _reply(8, json.loads(evidence) if marker else [])}


def test_plain_tool_gets_a_citeable_result_id(tmp_path, monkeypatch):
    from ama.evidence.ledger import EvidenceLane

    dataset = _dataset(tmp_path)
    turn = {"id": "t1", "observation": "What is the mean duration in hours?", "evidence": []}
    (dataset / "episodes.jsonl").write_text(json.dumps({"id": "case", "turns": [turn]}) + "\n",
                                          encoding="utf-8")
    tools = tmp_path / "plain_tools.py"
    tools.write_text(
        'from ama.tools import Tool\n'
        'TOOLS = [Tool("compute_mean", "Calculate a mean", {"type":"object","properties":{}}, '
        'lambda: {"mean": 8, "unit": "h"})]\n', encoding="utf-8")

    run = execute(dataset, PlainToolModel(), tools_path=tools, runs_root=tmp_path / "runs", grounding=True)
    resolver = Resolver(run)
    answer, = [row for row in resolver.claims("case")["claims"] if row.get("part") == "answer"]
    binding, = resolver.lookup("case", answer["claim_id"])["references"]
    assert binding["evidence_id"].startswith("ev_")
    assert binding["visibility"] == "visible"
    assert binding["source"]["status"] == "response_only"
    assert binding["source"]["value"] == {"mean": 8, "unit": "h"}
    assert resolver.received("case", answer["claim_id"])["unregistered_tool_results"] == []

    monkeypatch.setattr(EvidenceLane, "annotate_ordinary_tool", lambda self, name, result: result)
    legacy = execute(dataset, PlainToolModel(), tools_path=tools, runs_root=tmp_path / "runs", grounding=True)
    row, = [row for row in evaluate(legacy, model=GroundingTestJudge())["claims"] if row["part"] == "answer"]
    assert row["unregistered_tool_result_ids"]
    assert row["role_outcome"] == "unjudged"
