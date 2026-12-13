"""Generate four invented tool-use fixtures through the normal CDM importer."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ama.importers.mimic_cdm import LAB_COLUMNS, TABLES, import_mimic_cdm
from ama.importers.mimic_cdm_benchmark import build_benchmark


def generate(out: Path) -> None:
    # These tiny, deliberately incomplete examples exercise file and tool contracts.
    cases = [
        ("appendicitis", "right lower", "Thickened appendix"),
        ("cholecystitis", "right upper", "Gallbladder wall thickening"),
        ("diverticulitis", "left lower", "Inflammation around a sigmoid diverticulum"),
        ("pancreatitis", "upper central", "Edema around the pancreas"),
    ]
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        tables = {name: [] for name in TABLES}
        groups = {}
        for i, (label, location, finding) in enumerate(cases, 1):
            groups[label] = [i]
            tables["history_of_present_illness"].append((i, f"Invented case with {location} abdominal pain."))
            tables["physical_examination"].append((i, f"Tenderness in the {location} abdomen."))
            tables["laboratory_tests"].append((i, 100, 10 + i, 4, 10))
            tables["radiology_reports"].append((i, f"demo-{i}", "CT", "abdomen", "Demo scan", finding))
            tables["discharge_diagnosis"].append((i, label))
        tables["lab_test_mapping"] = [(100, "White blood cells", "Blood", "Hematology", 4, "[100]")]
        for name, columns in {**TABLES, "lab_test_mapping": LAB_COLUMNS}.items():
            with (source / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                csv.writer(stream).writerows([columns, *tables[name]])
        (source / "pathology_ids.json").write_text(json.dumps(groups))
        (source / "LICENSE.txt").write_text("Synthetic fixtures. Contains no patient data.\n")
        import_mimic_cdm(source, source / "processed")
        build_benchmark(source / "processed/mimic_cdm_full_info",
                        source / "processed/mimic_cdm_interactive", out,
                        paired_interactive=True, per_class=1)

    # Replace the importer's credentialed-source cards for these artificial cases.
    for task in ("classification", "open_qa"):
        (out / task / "DATASET_CARD.md").write_text(
            f"# Synthetic CDM {task}\n\nFour invented cases for software tests only.\n")
        (out / task / "DATASET_CARD.zh-CN.md").write_text(
            f"# 合成 CDM {task}\n\n四个虚构病例，仅用于软件测试。\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
