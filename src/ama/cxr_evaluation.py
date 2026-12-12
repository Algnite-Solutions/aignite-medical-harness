"""Read-only replay of saved CXR runs, with separately versioned diagnostics.

No inference API calls, image loading, or writes to source run directories.
GREEN is optional local inference in an explicitly installed environment.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from ._vendor.automedbench_report.report_scorer import score_report_pair
from .cxr_report import CXRReportScorer, _mean, report_rows
from .cxr_report_v2 import CXRAssertionScorer, report_errors
from .data import load_dataset
from .evaluation import ScorerReport


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def offline_huggingface():
    previous = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    try:
        os.environ.update({key: "1" for key in previous})
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def validate_green_analysis(text: str):
    """Reject malformed judge output that upstream can otherwise parse as zero."""
    sections = {}
    for category in ("Clinically Significant Errors", "Matched Findings"):
        match = re.search(r"\[" + category + r"\]:\s*(.*?)(?:\n\s*\n|\Z)", text, re.S)
        if not match or not match.group(1).strip():
            raise ValueError("GREEN explanation is missing required sections")
        sections[category] = match.group(1).strip()
    errors = sections["Clinically Significant Errors"]
    if not re.match(r"No\b", errors):
        # Official outputs can omit categories whose count is zero. Require at
        # least one valid category, and reject malformed/duplicate supplied rows.
        category_lines = [line.strip() for line in errors.splitlines() if line.lstrip().startswith("(")]
        seen = set()
        if not category_lines:
            raise ValueError("GREEN explanation has malformed error counts")
        for line in category_lines:
            match = re.match(r"\(([a-f1-6])\) .+: \d+\.", line)
            if not match:
                raise ValueError("GREEN explanation has malformed error counts")
            token = match[1]
            category = ord(token) - ord("a") if token.isalpha() else int(token) - 1
            if category in seen:
                raise ValueError("GREEN explanation has malformed error counts")
            seen.add(category)
    matches = sections["Matched Findings"]
    if not re.match(r"No\b", matches) and not re.match(r"\d+\.", matches):
        raise ValueError("GREEN explanation has malformed matched-finding counts")


def load_run(run: Path, dataset_dir: Path | None = None):
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("mode") != "run":
        raise ValueError("only saved benchmark runs can be replayed")
    source = dataset_dir or Path(manifest["dataset_dir"])
    dataset = load_dataset(source, with_targets=True)
    ids = manifest["episode_ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("manifest must have unique, nonempty episode_ids")
    dataset.episodes = [dataset.episode(eid) for eid in ids]
    expected = {ep.id: [turn.id for turn in ep.turns] for ep in dataset.episodes}
    if expected != manifest["expected_turns"]:
        raise ValueError("dataset turns do not match inference manifest")
    decisions, seen = {}, set()
    for line in (run / "decisions.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["episode_id"], row["turn_id"]
        if key in seen or key[0] not in expected or key[1] not in expected[key[0]]:
            raise ValueError("duplicate or unexpected saved Decision")
        seen.add(key)
        decisions.setdefault(key[0], []).append(row)
    # Do not copy messages or credentials into the output. Missing rows are retained
    # by expected_rows and score zero, rather than silently shrinking the cohort.
    paths = [run / name for name in ("manifest.json", "decisions.jsonl", "metrics.json", "messages.json")]
    paths += [source / name for name in ("dataset.json", "episodes.jsonl", "targets.jsonl",
                                        "instructions.txt", "eval.json")]
    hashes = {str(p.resolve()): sha256(p) for p in paths if p.exists()}
    return dataset, decisions, manifest, hashes


def diagnostics(dataset, decisions, v1: ScorerReport, v2: ScorerReport) -> dict:
    cases = []
    for episode_id, row, reference, text in report_rows(dataset, decisions):
        old = next(c for c in v1.per_episode[episode_id].turns if c.turn_id == row["turn_id"])
        new = next(c for c in v2.per_episode[episode_id].turns if c.turn_id == row["turn_id"])
        pair = score_report_pair(reference, text or "")
        cases.append({"episode_id": episode_id, "turn_id": row["turn_id"],
                      "strict_ama": old.strict_output_compliance,
                      "v1_valid": old.valid_answer, "v2_valid": new.valid_answer,
                      "v1_score": old.primary_score, "v2_score": new.primary_score,
                      "v1_labels": {"reference": pair["reference_positive_labels"],
                                    "prediction": pair["predicted_positive_labels"]},
                      "v1_counts": {k: pair[k] for k in ("tp", "fp", "fn")},
                      "v1_double_empty": not pair["reference_positive_labels"] and not pair["predicted_positive_labels"],
                      "v2_assertions": new.metadata["diagnostics"]})
    groups = {}
    for name, rows in (("strict", [c for c in cases if c["strict_ama"] is True]),
                       ("non_strict", [c for c in cases if c["strict_ama"] is False]),
                       ("format_unknown", [c for c in cases if c["strict_ama"] is None])):
        groups[name] = {"count": len(rows), "v1_mean": _mean([c["v1_score"] for c in rows]),
                        "v2_mean": _mean([c["v2_score"] for c in rows])}
    return {"format_groups_diagnostic_only": groups, "cases": cases,
            "v1_valid_double_empty_cases": sum(c["v1_valid"] and c["v1_double_empty"] for c in cases),
            "warning": "format-defined subgroups are selected by model output; not causal comparisons"}


def constant_baselines(dataset) -> dict:
    """Report simple failure baselines alongside the real model outputs."""
    reports = {
        "uninformative_placeholder": "The provided examination is described in this report. "
                                    "Additional details are unavailable in this placeholder.",
        "generic_normal": "The lungs are clear. No pleural effusion or pneumothorax is identified. "
                          "No acute cardiopulmonary abnormality.",
    }
    result = {}
    for name, text in reports.items():
        rows = {ep.id: [{"turn_id": turn.id, "termination": "completed",
                        "decision": {"answer": {"findings": text}}} for turn in ep.turns]
                for ep in dataset.episodes}
        result[name] = {"synthetic_text": text}
        for version, scorer in (("v1", CXRReportScorer()), ("v2", CXRAssertionScorer())):
            report = scorer.score(dataset, rows)
            result[name][version] = report.model_dump(mode="json", include={"aggregate"})["aggregate"]
    return result


def score_green(dataset, decisions, *, model_dir: Path, output_dir: Path, cpu=False) -> dict:
    """Optional official GREEN 0.0.13, using only a local checkpoint.

    No fallback to a lexical/rule score. Failed reports remain zero; judge errors
    abort the evaluation rather than fabricating a numeric clinical score.
    Checkpoint hashes and runtime versions are recorded for reproducibility.
    """
    if version("green_score") != "0.0.13":
        raise ValueError("GREEN requires the separately installed green_score==0.0.13")
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        raise ValueError("GREEN requires a complete local checkpoint directory")
    weights = sorted(model_dir.glob("*.safetensors")) or sorted(model_dir.glob("pytorch_model*.bin"))
    if not weights:
        raise ValueError("GREEN checkpoint contains no local model weights")
    # Hash checkpoint weights too: a directory name or mutable model ID is not a pin.
    files = weights + sorted(model_dir.glob("*.json")) + sorted(model_dir.glob("*.model"))
    checkpoint_hashes = {p.name: sha256(p) for p in files}
    rows = list(report_rows(dataset, decisions))
    valid_indices = [i for i, (_, _, _, text) in enumerate(rows) if not report_errors(text)]
    scores = [0.0] * len(rows)
    if valid_indices:
        from green_score import GREEN
        from green_score.utils import make_prompt

        # Upstream can otherwise consult Hugging Face even with a local model.
        with offline_huggingface():
            judge = GREEN(str(model_dir.resolve()), output_dir=str(output_dir), cpu=cpu,
                          compute_summary_stats=False)
            judge.batch_size = 1
            for i in valid_indices:
                chat = [{"from": "human", "value": make_prompt(rows[i][2], rows[i][3])},
                        {"from": "gpt", "value": ""}]
                prompt = judge.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                if len(judge.tokenizer(prompt, truncation=False)["input_ids"]) > 1536:
                    raise ValueError("GREEN prompt exceeds 1536 tokens; refusing silent truncation")
            _, _, values, _, frame = judge([rows[i][2] for i in valid_indices],
                                           [rows[i][3] for i in valid_indices])
        # Preserve raw judge output even if parsing/validation below fails.
        # This file is diagnostic evidence, not an accepted clinical score.
        frame.to_json(output_dir / "green-analysis.raw.json", orient="records", indent=2)
        if len(values) != len(valid_indices):
            raise ValueError("GREEN returned the wrong number of scores")
        for i, value in zip(valid_indices, values):
            if value is None or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                raise ValueError("GREEN judge failure: missing/nonfinite/out-of-range score")
            scores[i] = float(value)
        # Upstream can parse malformed judge text as zero. Require explicit sections
        # before accepting its scores, and save the explanation for failure analysis.
        if len(frame["green_analysis"]) != len(valid_indices):
            raise ValueError("GREEN explanation count does not match evaluated reports")
        for text in frame["green_analysis"]:
            validate_green_analysis(text)
    return {"scorer": "green_0.0.13", "aggregate": {"cases_total": len(rows),
            "valid_reports": len(valid_indices), "mean_green": _mean(scores)},
            "per_case": [{"episode_id": eid, "turn_id": row["turn_id"], "score": value}
                         for (eid, row, _, _), value in zip(rows, scores)],
            "protocol": {"package_version": "0.0.13", "batch_size": 1, "cpu": cpu,
                         "torch_dtype": "float16", "quantized": False,
                         "max_prompt_tokens": 1536, "upstream_max_total_tokens": 2048,
                         "checkpoint_sha256": checkpoint_hashes,
                         "runtime_versions": {p: version(p) for p in ("torch", "transformers", "green_score")},
                         "local_inference_only": True, "invalid_report_policy": "zero; all expected turns retained",
                         "limitations": "reference-based language-model judge; not image-grounded clinical accuracy"}}


def _frozen_v1_turn(turn: dict) -> dict:
    metrics = turn["metrics"]
    return {
        "turn_id": turn["turn_id"], "termination": turn["termination"],
        "report_format_valid": turn["valid_answer"], "case_score": turn["primary_score"],
        "observation_f1": metrics["observation_f1"], "rouge_l_f1": metrics["rouge_l_f1"],
        "label_exact_match": metrics["label_exact_match"], **turn["metadata"],
    }


def _matches_v1(saved: dict, replay: dict) -> bool:
    """Compare all original V1 scores, including immutable runs saved before ScorerReport."""
    per_episode, aggregate = replay["per_episode"], replay["aggregate"]
    if "primary_metric" not in saved:
        # Only the replay copy is projected into the original CXR file format.
        per_episode = {
            eid: {"turns": [_frozen_v1_turn(t) for t in ep["turns"]]}
            for eid, ep in per_episode.items()
        }
        aggregate = {k: v for k, v in aggregate.items() if k not in {"completion", "valid_answer_rate"}}
        aggregate["case_mean_score"] = aggregate["case_mean_score"]["value"]
    elif saved["primary_metric"] != replay["primary_metric"]:
        return False
    return saved["per_episode"] == per_episode and aggregate.items() <= saved["aggregate"].items()


def evaluate_runs(runs: list[Path], output: Path, *, dataset_dir: Path | None = None,
                  green_model: Path | None = None, green_cpu=False) -> dict:
    if output.exists():
        raise ValueError("output must be a new directory; historical results are never overwritten")
    if any(output.resolve().is_relative_to(run.resolve()) for run in runs):
        raise ValueError("output must be outside historical run directories")
    evaluated, hashes, cohort = [], {}, None
    for run in runs:
        dataset, decisions, manifest, inputs = load_run(run, dataset_dir)
        identity = [(eid, row["turn_id"], ref) for eid, row, ref, _ in report_rows(dataset, decisions)]
        if cohort is not None and cohort != identity:
            raise ValueError("runs must use the same ordered cohort and reference findings")
        cohort = identity
        if any(path in hashes and hashes[path] != digest for path, digest in inputs.items()):
            raise ValueError("shared evaluation input changed between runs")
        hashes.update(inputs)
        v1 = CXRReportScorer().score(dataset, decisions)
        v2 = CXRAssertionScorer().score(dataset, decisions)
        replay = v1.model_dump(mode="json")
        saved_path = run / "metrics.json"
        verified = None
        if saved_path.exists():
            saved = json.loads(saved_path.read_text()).get("scored", {})
            if saved.get("scorer") == v1.scorer:
                verified = _matches_v1(saved, replay)
                if not verified:
                    raise ValueError("v1 replay differs from saved metrics; investigate before comparing")
        evaluated.append({"model": manifest["model"], "run_id": manifest["run_id"],
                          "v1_replay_matches_saved": verified, "v1": replay, "v2": v2.model_dump(mode="json"),
                          "diagnostics": diagnostics(dataset, decisions, v1, v2),
                          "green": {"status": "not_requested"}})
    if not evaluated:
        raise ValueError("at least one run is required")
    output.mkdir(parents=True)
    for index, (item, run) in enumerate(zip(evaluated, runs)):
        if green_model is not None:
            ds, rows, _, _ = load_run(run, dataset_dir)
            folder = output / f"green-{index:03d}"
            folder.mkdir()
            item["green"] = score_green(ds, rows, model_dir=green_model, output_dir=folder, cpu=green_cpu)
    code = [Path(__file__), Path(__file__).with_name("cxr_report.py"),
            Path(__file__).with_name("cxr_report_v2.py")]
    code += sorted((Path(__file__).parent / "_vendor" / "automedbench_report").glob("*.py"))
    result = {"input_sha256": hashes, "scorer_source_sha256": {p.name: sha256(p) for p in code},
              "models": evaluated, "constant_baselines": constant_baselines(dataset),
              "clinical_evaluation": "GREEN is independent and optional; no fallback"}
    if any(sha256(Path(path)) != digest for path, digest in hashes.items()):
        raise ValueError("source changed during evaluation; results were not written")
    (output / "comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result
