from tests.support import REPO
"""Check the shared-data entry point offline, including corrupted NAS copies."""
import builtins
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ama.importers import medagentbench as med
from ama.model import Model
from tests.support.fakes import FakeModel, decision


SCRIPT = REPO / "scripts/run_medagentbench.sh"


def run_in_process(monkeypatch, folder, runs, *args):
    """Execute the shell's Python entry point with offline models and read guards."""
    code = SCRIPT.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    monkeypatch.chdir(SCRIPT.parent.parent)
    monkeypatch.setenv("DATASET_DIR", str(folder))
    monkeypatch.setenv("RUNS_DIR", str(runs))
    monkeypatch.setattr(sys, "argv", ["-", *args])
    with pytest.raises(SystemExit) as result:
        exec(compile(code, str(SCRIPT), "exec"), {"__name__": "__main__"})
    return result.value.code


def guard_private_reads(monkeypatch, folder, allowed=lambda: False):
    """Fail on any evaluator/provenance read, including reading bytes to hash."""
    private = {"targets.jsonl", "eval.json", "snapshot", "evaluator", "import_report.json"}

    def guarded(original):
        def open_file(file, *args, **kwargs):
            if isinstance(file, (str, bytes, os.PathLike)):
                path = Path(os.fsdecode(file)).resolve()
                if path.is_relative_to(folder):
                    if path.relative_to(folder).parts[0] in private and not allowed():
                        pytest.fail(f"Inference opened private file: {path}")
            return original(file, *args, **kwargs)
        return open_file

    monkeypatch.setattr(builtins, "open", guarded(builtins.open))
    monkeypatch.setattr(io, "open", guarded(io.open))


def command(*args, **settings):
    env = dict(os.environ, PYTHON_BIN=sys.executable, **settings)
    # Offline commands must not require API credentials or a personal config.
    env.pop("MEDAI_API_KEY", None)
    env.pop("QWEN_API_KEY", None)
    return subprocess.run(["bash", str(SCRIPT), *args], env=env,
                          capture_output=True, text=True, timeout=20)


def test_help_without_data_or_keys():
    result = command("--help", AMA_DATA_PATH="/not-mounted", CONFIG="/no-config")
    assert result.returncode == 0
    assert "all does NOT import" in result.stdout


def test_import_using_snapshot(source, snapshot, tmp_path):
    root = tmp_path / "nas"
    folder = root / "processed/MedAgentBench"
    result = command("import", AMA_DATA_PATH=str(root), SOURCE_DIR=str(source),
                     SNAPSHOT_DIR=str(snapshot), FHIR_BASE="")
    assert result.returncode == 0, result.stderr
    dataset = json.loads((folder / "dataset.json").read_text())
    assert len(dataset["splits"]["test"]) == 300
    assert dataset["splits"]["smoke"] == list(med.SMOKE_IDS)
    # The same command must refuse to overwrite the shared data.
    result = command("import", AMA_DATA_PATH=str(root), SOURCE_DIR=str(source),
                     SNAPSHOT_DIR=str(snapshot), FHIR_BASE="")
    assert result.returncode == 1
    assert folder.is_dir()


@pytest.mark.parametrize("corruption", ["smoke", "facts"])
def test_run_rejects_corrupt_inputs(source, snapshot, tmp_path, monkeypatch, corruption):
    folder = tmp_path / "processed"
    med.import_medagentbench(source, folder, snapshot=snapshot)
    if corruption == "smoke":
        path = folder / "dataset.json"
        data = json.loads(path.read_text())
        data["splits"]["smoke"] = data["splits"]["smoke"][::-1]
        med._json(path, data)
    else:
        med._jsonl(folder / "cases.jsonl", [])
    model = FakeModel()
    model.config = dict(model.config)
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    guard_private_reads(monkeypatch, folder)
    runs = tmp_path / "runs"
    assert run_in_process(monkeypatch, folder, runs, "run", "offline") == 1
    assert not model.requests
    assert not runs.exists()


@pytest.mark.parametrize("private_files", ["missing", "malformed", "blocked"])
def test_run_without_evaluator_or_provenance_reads(source, snapshot, tmp_path, monkeypatch, private_files):
    folder = tmp_path / "processed"
    med.import_medagentbench(source, folder, snapshot=snapshot)
    for name in ("targets.jsonl", "eval.json", "import_report.json", "snapshot", "evaluator"):
        path = folder / name
        files = list(path.rglob("*")) if path.is_dir() else [path]
        for item in files:
            if item.is_file():
                if private_files == "missing":
                    item.unlink()
                elif private_files == "malformed":
                    item.write_text("not valid JSON or evaluator code")
    model = FakeModel(*(decision(answer={"completed": True}) for _ in med.SMOKE_IDS))
    model.config = dict(model.config)
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: model)
    guard_private_reads(monkeypatch, folder)
    runs = tmp_path / "runs"
    assert run_in_process(monkeypatch, folder, runs, "run", "offline") == 0
    assert len(model.requests) == 30
    manifest_path, = runs.glob("*/model-1/*/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["episode_ids"] == list(med.SMOKE_IDS)
    assert manifest["termination"] == "completed"
    validation_path, = runs.glob("*/validation.json")
    report = json.loads(validation_path.read_text())
    assert report["scope"] == "run_inputs" and "sha256" not in report
    assert not list(runs.rglob("metrics.json"))


def test_all_finishes_inference_before_reading_references(source, snapshot, tmp_path, monkeypatch):
    from ama import cli

    # Valid reference patients allow the real scorer to run on every task type.
    tasks_path = source / "data/medagentbench/test_data_v2.json"
    tasks = json.loads(tasks_path.read_text())
    for task in tasks:
        task["eval_MRN"] = "M1"
        if "sol" in task:
            task["sol"] = ["M1"]
    med._json(tasks_path, tasks)
    folder = tmp_path / "processed"
    med.import_medagentbench(source, folder, snapshot=snapshot)
    models = [FakeModel(*(decision(answer={"completed": True}) for _ in med.SMOKE_IDS))
              for _ in range(2)]
    for model in models:
        model.config = dict(model.config)
    pending = iter(models)
    monkeypatch.setattr(Model, "from_config", lambda *a, **kw: next(pending))
    evaluating = False
    evaluated = []
    original_eval = cli._eval_run

    def evaluate(path):
        nonlocal evaluating
        assert [len(model.requests) for model in models] == [30, 30]
        evaluating = True
        try:
            result = original_eval(path)
            evaluated.append(path)
            return result
        finally:
            evaluating = False

    monkeypatch.setattr(cli, "_eval_run", evaluate)
    guard_private_reads(monkeypatch, folder, allowed=lambda: evaluating)
    runs = tmp_path / "runs"
    assert run_in_process(monkeypatch, folder, runs, "all", "offline-1", "offline-2") == 0
    assert len(evaluated) == 2
    for path in evaluated:
        metrics = json.loads((path / "metrics.json").read_text())
        assert set(metrics["scored"]["per_episode"]) == set(med.SMOKE_IDS)
        summary = json.loads((path / "summary.json").read_text())
        assert summary["termination_counts"] == {"completed": len(med.SMOKE_IDS)}
        assert summary["api_error_count"] == 0
