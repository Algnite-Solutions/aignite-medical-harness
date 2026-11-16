"""Synthetic VQA-RAD sources and frozen cohorts for tests."""
import hashlib
import io
import json
from pathlib import Path

import pytest

from ama.importers.vqa_rad import REPO, REVISION, import_vqa_rad

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")
Image = pytest.importorskip("PIL.Image")

def source_fixture(root: Path, *, invalid=None):
    """Mimic the pinned snapshot's layout, never download or redistribute real QA."""
    rows = {}
    for split, answers in {"train": ["privateorchid", "yes", "two lesions"],
                           "test": ["no", "IVC", "yes", "positive"]}.items():
        rows[split] = []
        for i, answer in enumerate(answers):
            stream = io.BytesIO()
            Image.new("RGB", (6, 5), (i * 50, 100, 120)).save(stream, format="PNG")
            rows[split].append({"image": {"bytes": stream.getvalue(), "path": "unused.png"},
                                "question": f"Synthetic question {i}?", "answer": answer})
    if invalid:
        rows["test"][0].update(invalid)
    snapshot = root / "snapshot" / "data"
    snapshot.mkdir(parents=True)
    files = []
    for split, values in rows.items():
        path = snapshot / f"{split}-00000-of-00001.parquet"
        pq.write_table(pa.Table.from_pylist(values), path)
        files.append({"path": f"data/{path.name}", "bytes": path.stat().st_size,
                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    # A manifest is not proof of authenticity; these files are deliberately synthetic.
    (root / "source-manifest.json").write_text(json.dumps({
        "repo_id": REPO, "revision": REVISION, "files": files,
        "fixture": "synthetic test data, not the upstream snapshot",
    }))
    return root


def cohort_fixture(tmp_path, count=3):
    from scripts import vqa_rad_benchmark as protocol
    dataset = tmp_path / "dataset"
    import_vqa_rad(source_fixture(tmp_path / "source"), dataset)
    root = tmp_path / "cohort"
    cohort = protocol.prepare(dataset, root, count=count)
    return dataset, root, cohort
