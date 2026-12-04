import json
from io import BytesIO
from pathlib import Path

import pytest

from ama import agentclinic_toolbox as toolbox
from ama.agentclinic import NOTEBOOK_LIMIT, run_interactive_cases, run_pilot
from ama.data import load_dataset
from ama.importers.agentclinic_tools import make_tools
from tests.support.dataset_contracts import agentclinic
from tests.support.fakes import FakeModel, call, calls, decision


def test_patient_and_measurement_release_only_requested_fields(tmp_path, monkeypatch):
    directory, _, _ = agentclinic(tmp_path, monkeypatch)
    dataset = load_dataset(directory)
    episode = dataset.episodes[0]
    assert not dataset.targets
    assert episode.turns[0].evidence[0].text == "Synthetic presentation 1"
    patient, test = make_tools(directory, episode.id)
    assert patient.invoke('{"question":"History"}').text == '"Private history 1"'
    result = test.invoke('{"test":"test_a"}')
    assert result.text == '"Test findings 1"'
    assert result.evidence_ids == ["measurement-2"]
    unavailable = test.invoke('{"test":"Unknown"}')
    assert unavailable.text == "Information unavailable."
    assert not unavailable.evidence_ids


class ScriptedDoctor(FakeModel):
    def complete(self, history, tools=None):
        self.requests.append(history.copy())
        system = history[0]["content"]
        actions = sum(message["role"] == "tool" for message in history)
        if actions == 0:
            question = "Focused history" if "<notebook>" in system else "History"
            return calls(call("ask_patient", json.dumps({"question": question}), id="patient"))
        if actions == 1:
            return calls(call("request_test", '{"test":"Test A"}', id="test"))
        return {"role": "assistant", "content": decision(answer={"diagnosis": "Candidate diagnosis"})}


class ScriptedSimulator(FakeModel):
    def complete(self, history, tools=None):
        self.requests.append(history.copy())
        system = history[0]["content"]
        data = json.loads(history[1]["content"])
        if "entire notebook" in system:
            assert data["reference_diagnosis"].startswith("Scoring-only diagnosis ")
            assert not any(message["role"] == "system" for message in data["conversation"])
            text = "Ask more focused questions. " * 50
        else:
            assert "Scoring-only diagnosis" not in json.dumps(data)
            if "patient or caregiver" in system:
                assert set(data["facts"]) == {"patient"}
                text = data["facts"]["patient"]["History"]
            else:
                assert set(data["facts"]) == {"exams", "tests"}
                text = data["facts"]["tests"]["Test A"]
        return {"role": "assistant", "content": text}


def test_interactive_requires_separate_tool_rounds(tmp_path, monkeypatch):
    dataset, _, _ = agentclinic(tmp_path, monkeypatch)
    episode_id = load_dataset(dataset).episodes[0].id
    batched_doctor = FakeModel(calls(
        call("ask_patient", '{"question":"History"}', id="patient"),
        call("request_test", '{"test":"Test A"}', id="test"),
    ), decision(answer={"diagnosis": "Candidate diagnosis"}))

    for name, doctor, expected_rounds in (("sequential", ScriptedDoctor(), 2), ("batched", batched_doctor, 1)):
        report = run_interactive_cases(dataset, tmp_path / name, [episode_id], doctor=doctor,
                                       simulator=ScriptedSimulator(), moderator=FakeModel("Yes"), verify_actions=True)
        case = report["result"]["cases"][episode_id]
        assert case["tool_evidence_seen"] == ["ask_patient", "request_test"]
        assert case["tool_rounds"] == expected_rounds
        assert case["sequential_history_and_test"] is (expected_rounds == 2)
        assert case["required_tools_exercised"] is (expected_rounds == 2)
        assert report["status"] == ("completed" if expected_rounds == 2 else "incomplete")


def test_notebook_pilot_archives_paired_runs_and_isolates_references(tmp_path, monkeypatch):
    directory, _, _ = agentclinic(tmp_path, monkeypatch)
    out = tmp_path / "pilot"
    simulator = ScriptedSimulator()
    moderator = FakeModel(*(["Yes"] * 10 + ["No"] * 9 + ["uncertain"]))
    result = run_pilot(directory, out, doctor=ScriptedDoctor(), simulator=simulator, moderator=moderator)
    assert result["status"] == "incomplete"  # A failed judge is not a diagnostic error.
    assert result["arms"]["baseline"]["accuracy"] == 1
    assert result["arms"]["notebook"]["accuracy"] is None
    assert result["arms"]["notebook"]["total"] == 10
    assert result["arms"]["notebook"]["technical_failures"] == 1
    assert set(result["comparison"]["cases_with_different_tool_actions"]) == set(result["evaluation_ids"])
    assert set(result["development_ids"]).isdisjoint(result["evaluation_ids"])
    assert len((out / "notebook-frozen.txt").read_text()) <= NOTEBOOK_LIMIT
    assert (out / "notebook-frozen.txt").read_text() == (out / "notebook-5.txt").read_text()
    notebook_requests = [json.loads(history[1]["content"]) for history in simulator.requests
                         if "entire notebook" in history[0]["content"]]
    assert [item["reference_diagnosis"] for item in notebook_requests] == [
        f"Scoring-only diagnosis {index}" for index in range(1, 6)]
    for arm in result["arms"].values():
        archived = (Path(arm["run"]) / "messages.json").read_text()
        assert "Scoring-only diagnosis" not in archived
    assert json.loads((out / "report.json").read_text()) == result
    assert "| notebook | 0 | 10 | 1 | Unavailable |" in (out / "report.md").read_text()


def test_missing_diagnosis_stays_in_denominator(tmp_path, monkeypatch):
    directory, _, _ = agentclinic(tmp_path, monkeypatch)
    result = run_pilot(directory, tmp_path / "smoke", doctor=FakeModel(decision(answer=None)),
                       simulator=FakeModel(), moderator=FakeModel(), smoke=True)
    arm = result["arms"]["smoke"]
    assert result["status"] == "incomplete"
    assert (arm["correct"], arm["total"], arm["accuracy"]) == (0, 1, 0)


def test_malformed_doctor_tool_arguments_count_as_model_behavior(tmp_path, monkeypatch):
    directory, _, _ = agentclinic(tmp_path, monkeypatch)
    doctor = FakeModel(calls(call("ask_patient", "{}", id="bad")),
                       calls(call("ask_patient", '{"question":"History"}', id="patient")),
                       calls(call("request_test", '{"test":"Test A"}', id="test")),
                       decision(answer={"diagnosis": "Candidate diagnosis"}))
    result = run_pilot(directory, tmp_path / "smoke", doctor=doctor,
                       simulator=ScriptedSimulator(), moderator=FakeModel("Yes"), smoke=True)
    case = next(iter(result["arms"]["smoke"]["cases"].values()))
    assert result["status"] == "completed"
    assert case["tool_failures"] == 1
    assert case["simulator_failures"] == 0
    assert not case["technical_failure"]


def test_empty_output_at_token_limit_counts_as_missing_diagnosis(tmp_path, monkeypatch):
    directory, _, _ = agentclinic(tmp_path, monkeypatch)
    doctor = FakeModel({"role": "assistant", "content": None})
    doctor.last_response_metadata = {"finish_reason": "length", "text_content_present": False, "tool_call_count": 0}
    result = run_pilot(directory, tmp_path / "smoke", doctor=doctor,
                       simulator=FakeModel(), moderator=FakeModel(), smoke=True)
    arm = result["arms"]["smoke"]
    row = next(iter(arm["cases"].values()))
    assert row["termination"] == "output_limit"
    assert arm["technical_failures"] == 0
    assert (arm["correct"], arm["total"], arm["accuracy"]) == (0, 1, 0)


@pytest.mark.parametrize("require_retrieval", [True, False])
def test_toolbox_runs_all_conditions_and_records_real_retrieval_events(tmp_path, monkeypatch, require_retrieval):
    directory, _, _ = agentclinic(tmp_path, monkeypatch)
    source = json.loads((directory / "import_report.json").read_text())
    monkeypatch.setattr(toolbox, "SOURCE_SHA256", source["source_sha256"])
    book = tmp_path / "book.jsonl"
    book.write_text(json.dumps({"id": "one", "title": "Test reference", "content": "Diplopia and muscle weakness."}) + "\n")
    requests = []

    def fake_pubmed(url, timeout):
        requests.append(url)
        if "esearch.fcgi" in url:
            return BytesIO(b'{"esearchresult":{"idlist":["100"]}}')
        return BytesIO(b'<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>100</PMID><Article>'
                       b'<ArticleTitle>Diplopia</ArticleTitle><Abstract><AbstractText>Clinical research.</AbstractText>'
                       b'</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>')

    monkeypatch.setattr(toolbox, "urlopen", fake_pubmed)

    class ToolboxDoctor(ScriptedDoctor):
        def complete(self, history, tools=None):
            names = {tool["function"]["name"] for tool in tools or []}
            research = next(iter(names & {"research_book", "research_web"}), None)
            if require_retrieval and research and sum(message["role"] == "tool" for message in history) == 2:
                return calls(call(research, '{"query":"diplopia"}', id="research"))
            return super().complete(history, tools)

    class ToolboxSimulator(ScriptedSimulator):
        def complete(self, history, tools=None):
            system = history[0]["content"]
            if system == toolbox.REFLECT:
                assert json.loads(history[1]["content"])["reference_diagnosis"].startswith("Scoring-only")
                return {"role": "assistant", "content": "Check for progression and corresponding exam findings."}
            if system == toolbox.SELECT:
                options = json.loads(history[1]["content"])["development_presentations"]
                return {"role": "assistant", "content": next(iter(options))}
            return super().complete(history, tools)

    result = toolbox.run_toolbox(directory, tmp_path / "toolbox", doctor=ToolboxDoctor(), simulator=ToolboxSimulator(),
                                 moderator=FakeModel(*(["Yes"] * 12)), book_corpus=book, cases=1,
                                 require_retrieval=require_retrieval)
    assert result["status"] == "completed"
    assert tuple(result["arms"]) == toolbox.ARMS
    assert all(arm["coverage"] == 1 for arm in result["arms"].values())
    case, = result["evaluation_ids"]
    rows = {name: arm["cases"][case] for name, arm in result["arms"].items()}
    assert all(row["sequential_history_and_test"] and row["patient_and_measurement_evidence"] for row in rows.values())

    def instructions(row):
        archive = json.loads((Path(row["run"]) / "messages.json").read_text())
        return archive[case][0]["content"]

    for name, expected in (("adaptive-rag-book", "book:one"), ("adaptive-rag-web", "pubmed:100")):
        row = rows[name]
        assert row["retrieved_evidence"] == ([expected] if require_retrieval else [])
        assert row["retrieval_seen"] is require_retrieval
        assert "Scoring-only diagnosis" not in (Path(row["run"]) / "messages.json").read_text()
    if require_retrieval:
        assert len(requests) == 2 and "term=diplopia" in requests[0]
    else:
        assert requests == []
    assert toolbox.ZERO_SHOT in instructions(rows["zero-shot-cot"])
    assert "Use one separate, solved development example" in instructions(rows["one-shot-cot"])
    assert "<notebook>\nAsk more focused questions." in instructions(rows["notebook"])
    for name in ("one-shot-cot", "reflection-cot"):
        assert rows[name]["development_example"] in result["development_ids"]
    assert "Check for progression" in instructions(rows["reflection-cot"])
    assert "Scoring-only diagnosis" not in instructions(rows["reflection-cot"])


def test_toolbox_does_not_count_research_released_after_last_model_response(tmp_path):
    search = toolbox.Research("research_book", "Search book", lambda query: [])
    call_id = "research"
    messages = calls(call(search.name, '{"query":"diplopia"}', id=call_id))
    (tmp_path / "messages.json").write_text(json.dumps({"case": [messages, {"role": "tool", "content": "result"}]}))
    event = {"kind": "evidence_release", "episode_id": "case", "source": "tool",
             "tool_call_id": call_id, "name": search.name, "evidence_ids": ["book:one"]}
    (tmp_path / "diagnostics.jsonl").write_text(json.dumps(event) + "\n")
    result = toolbox._coverage(tmp_path, "case", search)
    assert result["retrieved_evidence"] == ["book:one"]
    assert not result["retrieval_seen"]
