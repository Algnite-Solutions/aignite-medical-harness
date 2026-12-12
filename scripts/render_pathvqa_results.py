"""Render the public PathVQA summary as a PR-ready Markdown table."""
import argparse
import json
from pathlib import Path


def render(summary: dict) -> str:
    rows = ["| Configuration | Completed | Valid answers | Binary accuracy | Open EM | Open token F1 | Strict AMA format | Retries |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in summary["runs"]:
        scores = run["aggregate"]
        quality = scores["output_quality"]["strict_output_compliance"]
        completed = run["termination_counts"].get("completed", 0)
        valid = scores["valid_answer_rate"]
        binary = scores["binary_accuracy"]
        open_em = scores["open_exact_match"]
        open_f1 = scores["open_token_f1"]["value"]
        open_f1_text = "n/a" if open_f1 is None else f"{open_f1:.4f}"
        rows.append(f"| `{run['alias']}` | {completed}/{valid['den']} | "
                    f"{valid['num']}/{valid['den']} | "
                    f"{binary['num']:.0f}/{binary['den']} | {open_em['num']:.0f}/{open_em['den']} | "
                    f"{open_f1_text} | {quality['num']}/{quality['den']} | "
                    f"{run['n_retries']} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    table = render(json.loads(args.summary.read_text(encoding="utf-8")))
    if args.out:
        args.out.write_text(table, encoding="utf-8")
    else:
        print(table, end="")


if __name__ == "__main__":
    main()

