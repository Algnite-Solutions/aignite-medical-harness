from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree

from openpyxl import Workbook
import pytest

from ama import cli
from ama.data import load_dataset, validate_visible_files
from ama.evidence.lookup import Resolver
from ama.evidence.origins import locate_origins
from ama.evidence.sources import BlobStore
from ama.evidence.transport import observe_request
from ama.model import wire_messages
from tests.research.test_evidence import EvidenceRuntime, tool
from tests.support.fakes import FakeModel, calls
from tests.support.portable_io import portable_fixture_io


DEMO = Path(__file__).resolve().parents[2] / "datasets" / "grounding_demo"
EPISODE = "synthetic-calibration"


class DemoModel(FakeModel):
    def capture(self, history, tools):
        observe_request("chat_completions", {"model": self.config["model"], "messages": wire_messages(history),
                                            "tools": tools or []})
        self.requests.append(history)


class DemoChild(DemoModel):
    def complete(self, history, tools=None):
        step = len(self.requests)
        self.capture(history, tools)
        if step == 0:
            name = sha256(b"artifacts/pattern.png").hexdigest()[:20]
            return calls(tool("research_read_image", {"path": f"/input/resources/{name}.png",
                                                       "bbox": [8, 8, 16, 16]}, "region"),
                         tool("research_read_fields", {"path": "/input/cohort/calibration.jsonl",
                                                        "fields": [{"row": 1, "pointer": "/metrics/amount"}]}, "field"))
        if step == 1:
            results = {msg["tool_call_id"]: json.loads(msg["content"])["result"]
                       for msg in history if msg["role"] == "tool"}
            amount = results["field"]["fields"][0]
            submission = {"findings": {"color": "red", "calibration": amount["value"]},
                          "method": "Inspected the cropped image and calibration field.",
                          "limitations": ["Synthetic demo."], "artifacts": [],
                          "claims": [{"claim": "The square is red.", "evidence_ids": [results["region"]["evidence_id"]]},
                                     {"claim": "The calibration value is 7.", "evidence_ids": [amount["evidence_id"]]}]}
            return calls(tool("sandbox_write_file", {"path": "findings.json", "text": json.dumps(submission)}, "write"))
        return calls(tool("research_submit", {"path": "findings.json"}, "seal"))


class DemoParent(DemoModel):
    def complete(self, history, tools=None):
        self.capture(history, tools)
        delivery = next((msg for msg in history if msg.get("tool_call_id") == "delegate"), None)
        if delivery is None:
            return calls(tool("research_run", {"question": "Verify the image and calibration field."}, "delegate"))
        body = json.loads(delivery["content"].split("\nCiteable evidence IDs: ")[0])
        ids = [item["evidence_id"] for item in body["claim_evidence"]]
        return {"role": "assistant", "content": json.dumps({
            "answer": {"value": body["result"]["findings"], "evidence_ids": ids},
            "reasoning": [{"text": "The child verified both materials.", "evidence_ids": ids}],
        })}


def test_demo_validation_run_lookup_and_eval(tmp_path, monkeypatch, capsys):
    portable_fixture_io(monkeypatch)
    monkeypatch.setattr("ama.research.session.DockerRuntime", EvidenceRuntime)
    models = iter([DemoParent(), DemoChild()])
    monkeypatch.setattr(cli.Model, "from_config", lambda *args, **kwargs: next(models))
    assert cli.main(["validate", str(DEMO)]) == 0
    assert cli.main(["run", str(DEMO), "--episode", EPISODE, "--model", "fake", "--grounding",
                     "--research-config", str(DEMO / "research.json"), "--runs-root", str(tmp_path)]) == 0
    run, = tmp_path.iterdir()
    decision = json.loads((run / "decisions.jsonl").read_bytes())["decision"]
    assert decision["answer"] == {"color": "red", "calibration": 7}
    assert not any((run / "research").glob("*/input/targets.jsonl"))
    res = Resolver(run, source_root=DEMO / "sources")
    answer, = [row for row in res.claims(EPISODE)["claims"] if row.get("part") == "answer"]
    capsys.readouterr()
    assert cli.main(["evidence", "lookup", str(run), "--episode", EPISODE, "--claim", answer["claim_id"],
                     "--source-root", str(DEMO / "sources")]) == 0
    grounded = json.loads(capsys.readouterr().out)
    assert grounded["status"] == "recorded"
    image, field = [item["source"]["chain"]["references"][0] for item in grounded["references"]]
    assert image["image_read"]["status"] == "verified"
    assert image["source"]["value"]["original_region"] == [8, 8, 16, 16]
    original, = field["source"]["upstream"]["sources"]
    assert (original["status"], original["file"], original["row"], original["column"], original["value"]) == (
        "resolved", "calibration.csv", 2, 2, "7")
    assert cli.main(["eval", str(run)]) == 0
    assert json.loads((run / "metrics.json").read_bytes())["scorer"] == "unscored"


def test_validate_reports_invalid_dataset_without_loading_model(tmp_path, monkeypatch, capsys):
    def unavailable():
        raise AssertionError("offline validation must not load API settings")

    monkeypatch.setattr(cli, "_load_dotenv", unavailable)
    assert cli.main(["validate", str(tmp_path)]) == 1
    assert "dataset.json" in capsys.readouterr().err


def test_onboarded_xlsx_origins_resolve_by_sheet_row_and_column(tmp_path):
    source = tmp_path / "calibration.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.title = "Samples"
    sheet.append(["record_id", "amount"])
    sheet.append(["sample", 7])
    book.save(source)
    book.close()
    store = BlobStore(tmp_path / "grounding")
    digest = store.put(b'{"metrics":{"amount":7}}')
    mapping = {"schema": "ama-input-origins-v1", "input_sha256": digest, "format": "json",
               "materials": {"calibration": {"file": source.name, "kind": "xlsx", "sheet": "Samples",
                                             "sha256": sha256(source.read_bytes()).hexdigest(),
                                             "header_row": 1, "columns": {"record_id": 1, "amount": 2},
                                             "id_column": "record_id"}},
               "tables": [{"prefix": "/metrics", "material": "calibration", "rows": {"": {"number": 2, "key": "sample"}}}]}
    entry = {"sha256": digest, "origins_sha256": store.json(mapping)}
    result = locate_origins(store, entry, "/metrics/amount", source_root=tmp_path)
    assert result["status"] == "resolved"
    assert [(item["sheet"], item["row"], item["column"], item["value"]) for item in result["sources"]] == [
        ("Samples", 2, 2, 7)]


def test_evaluator_files_cannot_be_released_as_episode_evidence(tmp_path, capsys):
    dataset = tmp_path / "onboarded"
    copytree(DEMO, dataset)
    rows = dataset / "episodes.jsonl"
    case = json.loads(rows.read_bytes())
    case["turns"][0]["evidence"][0]["file"] = "targets.jsonl"
    rows.write_text(json.dumps(case) + "\n", encoding="utf-8")
    assert cli.main(["validate", str(dataset)]) == 1
    assert "unsafe file path" in capsys.readouterr().err
    with pytest.raises(ValueError, match="unsafe or missing evidence file"):
        validate_visible_files(load_dataset(dataset))
