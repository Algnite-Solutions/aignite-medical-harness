"""Join one target per row with the source decision."""

import json
from pathlib import Path

from ..schemas import EvaluationResult


def write_tables(directory: Path, rows: list[EvaluationResult]) -> None:
    with (directory / "facts.jsonl").open("x", encoding="utf-8") as facts:
        for row in rows:
            if row.dimension != "grounding":
                continue
            key = {
                "run_id": row.metadata["run_id"],
                "episode_id": row.episode_id,
                "observation_id": row.observation_id,
                "turn_index": row.turn_index,
            }
            for target in row.metadata["targets"]:
                facts.write(json.dumps({**key, **target}, ensure_ascii=False) + "\n")
