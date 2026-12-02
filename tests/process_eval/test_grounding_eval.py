"""Regression coverage for independent Grounding replay and scoring."""

import base64
import json
from pathlib import Path
import subprocess

import pytest

from ama.cli import main
from ama.evidence.lookup import Resolver
from ama.process_eval.codex_worker import dispatch
from ama.process_eval.grounding import evaluate
from ama.process_eval.grounding_codex import CodexCliModel, REPLY_SCHEMA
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


def test_standard_run_records_grounding_and_replays_without_a_judge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AMA_GROUNDING_SSH_HOST", raising=False)
    dataset = _dataset(tmp_path)
    model = FakeModel(_reply("yes", ["source"]), _reply("right", ["later"]))
    monkeypatch.setattr("ama.cli.Model.from_config", lambda *args, **kwargs: model)

    assert main(["run", str(dataset), "--model", "test"]) == 0
    run, = (tmp_path / "runs").iterdir()
    report = json.loads((run / "grounding" / "review.json").read_bytes())
    assert report["review_status"] == "replay_only"
    assert report["review_reason"] == "ssh_not_configured"
    assert len(report["claims"]) == 4
    assert report["aggregate"]["global_citation_recall"]["value"] is None
    assert "Apply the dataset-defined answer type to answer.value" in model.requests[0][0][0]["content"]


def test_standard_run_scores_after_finalizing_the_ledger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AMA_GROUNDING_SSH_HOST", "test-judge")
    dataset = _dataset(tmp_path)
    model = FakeModel(_reply("yes", ["source"]), _reply("right", ["later"]))
    monkeypatch.setattr("ama.cli.Model.from_config", lambda *args, **kwargs: model)
    judge = GroundingTestJudge()
    operations = []

    def ssh(command, *, input, **kwargs):
        assert command[0] == "ssh" and command[-2] == "test-judge"
        run, = (tmp_path / "runs").iterdir()
        manifest = json.loads((run / "manifest.json").read_bytes())
        assert manifest["termination"] == "completed"
        assert len(manifest["grounding_events_sha256"]) == 64
        request = json.loads(input)
        operations.append(request["operation"])
        if request["operation"] == "probe":
            reply = {"status": "ok", "version": "codex-cli test"}
        else:
            body = json.loads(request["prompt"].split("\n\n", 1)[1])
            assert body["available_ama_tools"] == []
            response = judge.complete(body["messages"])
            reply = {"status": "ok", "result": {"content": response["content"], "tool_calls": []}}
        return subprocess.CompletedProcess(command, 0, json.dumps(reply), "")

    monkeypatch.setattr("ama.process_eval.grounding_codex.subprocess.run", ssh)
    assert main(["run", str(dataset), "--model", "test"]) == 0
    run, = (tmp_path / "runs").iterdir()
    report = json.loads((run / "grounding" / "review.json").read_bytes())
    assert report["review_status"] == "reviewed"
    assert report["judge_config"]["transport"] == "ssh"
    assert report["aggregate"]["global_citation_recall"] == {"units": 4, "points": 4, "value": 1.0}
    assert report["claims"][0]["review"]["received"]["verified"]["valid"]
    assert report["claims"][0]["review"]["received"]["verified"]["input"]
    assert operations == ["probe"] + ["infer"] * report["judge_requests"]["total"]


def test_unavailable_ssh_judge_preserves_the_ledger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AMA_GROUNDING_SSH_HOST", "unavailable-judge")
    dataset = _dataset(tmp_path)
    model = FakeModel(_reply("yes", ["source"]), _reply("right", ["later"]))
    monkeypatch.setattr("ama.cli.Model.from_config", lambda *args, **kwargs: model)

    def unavailable(command, **kwargs):
        return subprocess.CompletedProcess(command, 255, "", "test SSH failure")

    monkeypatch.setattr("ama.process_eval.grounding_codex.subprocess.run", unavailable)
    assert main(["run", str(dataset), "--model", "test"]) == 0
    run, = (tmp_path / "runs").iterdir()
    report = json.loads((run / "grounding" / "review.json").read_bytes())
    assert report["review_status"] == "judge_unavailable"
    assert "ssh_connection_failed" in report["review_error"]
    assert report["claims"][0]["confirmed_cited_ids"] == ["source"]
    assert report["claims"][0]["citation_score"] is None


def test_ssh_adapter_transmits_attachment_bytes_instead_of_client_paths(tmp_path, monkeypatch):
    image = tmp_path / "client-image.png"
    image.write_bytes(b"image transport fixture")

    def ssh(command, *, input, **kwargs):
        request = json.loads(input)
        if request["operation"] == "probe":
            payload = {"status": "ok", "version": "codex-cli test"}
        else:
            actual, = request["attachments"]
            assert actual["suffix"] == ".png"
            assert base64.b64decode(actual["data"]) == image.read_bytes()
            body = json.loads(request["prompt"].split("\n\n", 1)[1])
            assert body["messages"][0]["content"] == [{"type": "image", "attachment": 1}]
            assert "client-image.png" not in input
            payload = {"status": "ok", "result": {"content": "review", "tool_calls": []},
                       "events": [{"type": "thread.started", "thread_id": "test-thread"}]}
        return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    monkeypatch.setattr("ama.process_eval.grounding_codex.subprocess.run", ssh)
    model = CodexCliModel(timeout=30, log=tmp_path / "calls.jsonl", purpose="judge", ssh_host="test-judge")
    result = model.complete([{"role": "user", "content": [{"type": "image", "path": str(image)}]}])
    assert result["content"] == "review"
    assert model.last_response_metadata == {"response_id": "test-thread"}


def test_codex_worker_runs_subscription_cli_with_staged_attachment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "unused-test-value")
    attachment = None

    def codex(command, *, input, env, **kwargs):
        nonlocal attachment
        assert "OPENAI_API_KEY" not in env
        assert "--ephemeral" in command and "--ignore-user-config" in command
        attachment = Path(command[command.index("--image") + 1])
        assert attachment.read_bytes() == b"image transport fixture"
        assert input == "test prompt"
        answer = Path(command[command.index("--output-last-message") + 1])
        answer.write_text('{"content":"review","tool_calls":[]}', encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, '{"type":"thread.started","thread_id":"test"}', "")

    monkeypatch.setattr("ama.process_eval.codex_worker.subprocess.run", codex)
    response = dispatch({"operation": "infer", "timeout": 30, "schema": REPLY_SCHEMA, "prompt": "test prompt",
                         "attachments": [{"suffix": ".png", "data": base64.b64encode(b"image transport fixture").decode()}]})
    assert response["status"] == "ok"
    assert response["result"]["content"] == "review"
    assert response["events"] == [{"type": "thread.started", "thread_id": "test"}]
    assert not attachment.exists()
