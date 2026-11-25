"""Synthetic pinned CSV and whole two-panel PNG for offline adapter tests."""
import csv
import json

from PIL import Image

from ama.importers.pmc_vqa import REPOSITORY, REVISION
from ama.regression.inputs import digest


def source_fixture(root, overrides=({},)):
    raw = root / "raw"
    images = raw / "images"
    images.mkdir(parents=True)
    name = "PMC123456_Fig1.jpg"
    # Deliberately store PNG data under a JPEG source suffix to exercise MIME selection.
    panel = Image.new("RGB", (10, 4), "red")
    panel.paste("blue", (5, 0, 10, 4))
    panel.save(images / name, format="PNG")
    base = {"Question": " What color is panel B? ", "Figure_path": name, "Answer": "Blue",
            "Answer_label": "C", "Choice A": " A: White ", "Choice B": " B:Red ",
            "Choice C": " C: Blue (Correct) ", "Choice D": " D: Green ",
            "Caption": "SECRET CAPTION", "Explanation": "SECRET EXPLANATION"}
    with (raw / "test_clean.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(base))
        writer.writeheader()
        writer.writerows({**base, **fields} for fields in overrides)
    manifest = root / "images.sha256"
    manifest.write_text(f"{digest(images / name)}  images/{name}\n")
    annotations_sha = digest(raw / "test_clean.csv")
    license_path = root / "article-licenses.json"
    license_path.write_text(json.dumps({
        "source": {"revision": REVISION, "sha256": "e" * 64}, "split_sha256": annotations_sha,
        "articles": {"PMC123456": {"license": "test fixture", "citation": "Synthetic citation", "pmid": None}},
    }))
    source_lock = root / "source.lock.json"
    source_lock.write_text(json.dumps({"dataset": {
        "revision": REVISION, "repository": REPOSITORY, "split": "test_clean",
        "annotations": {"path": "test_clean.csv", "sha256": annotations_sha},
        "images": {"manifest": manifest.name, "count": 1, "sha256": digest(manifest)},
        "article_licenses": {"sha256": "e" * 64, "index_path": license_path.name, "index_sha256": digest(license_path)},
    }}))
    return raw, source_lock
