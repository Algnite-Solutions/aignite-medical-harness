"""Import preserved remote rating responses without rerunning any model."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy


def main(root):
    module = runpy.run_path(str(root / "runner.py"))
    save = module["save"]
    count = 0
    failed = []
    for path in sorted((root / "execution_revisions/persistent_remote_batch").glob("state_*.json")):
        states = json.loads(path.read_text())
        for stage, attempt in [("initial", 1), ("format_retry", 2)]:
            for result in states.get(stage, {}).get("results", []):
                folder = root / "scores" / result["trajectory_id"] / result["judge"]
                original = dict(result)
                raw = original.pop("raw_response", None)
                if raw is not None:
                    save(folder / f"attempt-{attempt:02d}" / "raw_response.json", raw)
                if original.get("status") == "scored":
                    response = json.loads(raw["stdout"])
                    assert module["parse_score"](response["result"]) == original["score"]
                    assert all(k == original["requested_model"] or k.startswith(original["requested_model"] + "[") for k in response["modelUsage"])
                original["attempt"] = attempt
                save(folder / f"attempt-{attempt:02d}" / "judgment.json", original)
                save(folder / "result.json", original)
                count += 1
    jobs = json.loads((root / "jobs.json").read_text())
    summary = module["aggregate"](root, jobs)
    for job in jobs:
        for model in module["MODELS"]:
            p = root / "scores" / job["id"] / model / "result.json"
            if p.exists():
                r = json.loads(p.read_text())
                if r["status"] != "scored":
                    failed.append({"id": job["id"], "model": model, "error": r.get("error")})
    sources = json.loads((root / "source_checksums.json").read_text())
    changed = [name for name, digest in sources.items() if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest]
    save(root / "source_validation.json", {"checked_files": len(sources), "changed_files": changed})
    summary.update(imported_attempts=count, failures=failed, original_files_unchanged=not changed)
    save(root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))
    if changed:
        raise RuntimeError("Source checksums changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
