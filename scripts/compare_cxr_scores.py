#!/usr/bin/env python3
"""Compare frozen CXR reports without calling generation APIs or editing runs."""
import argparse
import json
from pathlib import Path

from ama.cxr_evaluation import evaluate_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="explicit relocated copy of the same frozen dataset")
    parser.add_argument("--green-model", type=Path, help="optional complete local GREEN checkpoint")
    parser.add_argument("--green-cpu", action="store_true", help="explicit slow CPU GREEN inference")
    args = parser.parse_args()
    result = evaluate_runs(args.run, args.out, dataset_dir=args.dataset,
                           green_model=args.green_model, green_cpu=args.green_cpu)
    for item in result["models"]:
        print(json.dumps({"model": item["model"], "v1": item["v1"]["aggregate"],
                          "v2": item["v2"]["aggregate"],
                          "green": item["green"].get("aggregate", item["green"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
