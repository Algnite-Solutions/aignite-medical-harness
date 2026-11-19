"""Run an already prepared CodeFuse score batch on the authenticated server."""
import json
from pathlib import Path
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


def run(root):
    root = Path(root)
    config = json.loads((root / "payload.json").read_text())
    single = config["single_call_source"]
    results = []

    def one(task):
        file = root / (task["trajectory_id"] + "_" + task["judge"] + ".json")
        if file.exists():
            return json.loads(file.read_text())
        result = {k: task[k] for k in ["trajectory_id", "judge", "requested_model"]}
        result.update(status="judge_failed", score=None)
        try:
            namespace = {"JOB": {"expected_hostname": config["expected_hostname"],
                                 "model": task["requested_model"], "system": config["system"],
                                 "input": config["inputs"][task["trajectory_id"]]}}
            exec(compile(single, "cfuse_single_call", "exec"), namespace)
            raw = namespace["OUT"]
            result["raw_response"] = raw
            if raw["returncode"] != 0 or raw.get("timeout"):
                raise RuntimeError("CLI error: " + raw.get("stderr", "")[-800:])
            response = json.loads(raw["stdout"])
            models = list(response.get("modelUsage", {}))
            expected = task["requested_model"]
            if not models or not all(x == expected or x.startswith(expected + "[") for x in models):
                raise ValueError("Actual model did not match explicitly requested model")
            if response.get("is_error") or response.get("num_turns") != 1:
                raise ValueError("Expected one successful tool-free scoring turn")
            text = response.get("result", "").strip()
            if not re.fullmatch(r"(?:10(?:\.0+)?|[0-9](?:\.[0-9]+)?)", text):
                raise ValueError("Expected only a 0--10 number")
            result.update(status="scored", score=float(text), actual_models=models,
                          seconds=raw["seconds"], usage=response.get("usage"))
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["finished_at_unix"] = time.time()
        file.write_text(json.dumps(result, ensure_ascii=False, indent=2))
        return result

    def progress():
        value = {"expected": len(config["tasks"]), "finished": len(results),
                 "scored": sum(r["status"] == "scored" for r in results),
                 "complete": len(results) == len(config["tasks"]), "results": results}
        tmp = root / "state.tmp"
        tmp.write_text(json.dumps(value, ensure_ascii=False))
        tmp.replace(root / "state.json")

    progress()
    with ThreadPoolExecutor(max_workers=3) as executor:
        for future in as_completed([executor.submit(one, task) for task in config["tasks"]]):
            result = future.result()
            results.append(result)
            progress()
            print(json.dumps({k: result.get(k) for k in ["trajectory_id", "judge", "status", "score", "error"]}), flush=True)


if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
