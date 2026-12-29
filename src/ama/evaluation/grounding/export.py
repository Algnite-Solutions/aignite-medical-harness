"""Flat, joinable Grounding artifacts derived from the canonical result rows."""
import json
from pathlib import Path

from ..schemas import EvaluationResult


def write_tables(directory: Path, rows: list[EvaluationResult]) -> None:
    """Export the two tables without re-reading histories or querying a judge."""
    with (directory / "facts.jsonl").open("x", encoding="utf-8") as facts, \
            (directory / "exams.jsonl").open("x", encoding="utf-8") as exams:
        for row in rows:
            if row.dimension != "grounding":
                continue
            meta = row.metadata
            key = {"run_id": meta["run_id"], "episode_id": row.episode_id,
                   "observation_id": row.observation_id, "turn_index": row.turn_index}
            if "targets" in meta:
                for target in meta["targets"]:
                    facts.write(json.dumps({**key, "protocol": meta["protocol"], **target},
                                           ensure_ascii=False) + "\n")
                continue
            sources = {s["id"]: s for s in meta["sources"]}
            for unit in meta["units"]:
                for fact in unit["facts"]:
                    record = {**key, "unit_kind": unit["kind"], "sentence_id": unit["id"],
                              "sentence": unit["text"], **fact,
                              "sources": [sources[ref] for ref in fact["evidence_refs"]]}
                    facts.write(json.dumps(record, ensure_ascii=False) + "\n")
            for exam in meta["exams"]:
                exams.write(json.dumps({**key, **exam}, ensure_ascii=False) + "\n")
