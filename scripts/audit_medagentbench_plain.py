"""Read-only, offline root-cause audit of the saved Task9 plain baseline.

Does not call models, FHIR, or rewrite original results. Counterfactual []
answers only expose grader behavior; they are not rescored model outcomes.
"""
from __future__ import annotations

import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "runs/experiments/medagentbench_task9_plain30_20261026_154536"
SEARCH = REPO / "runs/experiments/medagentbench_task9_search_20261026_162858"
OUT = ROOT / "audits" / ("root_causes_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
OUT.mkdir(parents=True, exist_ok=False)
checksums = {}


def read(path):
    path = Path(path)
    raw = path.read_bytes()
    checksums[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def no_network(*args, **kwargs):
    raise AssertionError("Network calls are forbidden in this offline audit")


socket.socket = socket.create_connection = no_network
results = read(ROOT / "final_results.json")["results"]
old = {r["case_id"]: r for r in read(ROOT / "execution_revisions/parallel8/analysis/per_case_analysis.json")}
run_dir = Path(read(ROOT / "active_execution.json")["aggregate_run_dir"])
cases = {r["id"]: r for r in read(run_dir / "test_data_v2.json")}
source_file = ROOT / "snapshot/local_data/medagentbench/refsol.py"
source = source_file.read_bytes()
checksums[str(source_file)] = hashlib.sha256(source).hexdigest()
tree = ast.parse(source)
tree.body = [n for n in tree.body if not (isinstance(n, ast.ImportFrom) and n.module == "utils")]
code = compile(tree, str(source_file), "exec")

# Human-reviewed, explicit value claims in the eight correct-code trajectories.
# These are not inferred from reasoning or from gold answers.
claims = {2: 3.9, 3: 3.1, 9: 3.8, 19: 3.5, 21: 4.2, 25: 4.0, 28: 4.7, 30: 3.2}
rows = []
reference_agreements = 0
for r in results:
    cid = r["case_id"]
    read(r["source_file"])
    assert checksums[r["source_file"]] == r["source_sha256"]
    cached = read(SEARCH / "evaluator/reference" / (cid + ".json"))
    refs = (r.get("grade") or {}).get("reference_queries", [])
    ref = refs[0] if refs else cached

    def observations(reference):
        return sorted((e["resource"]["id"], e["resource"]["effectiveDateTime"],
                       e["resource"]["valueQuantity"]["value"])
                      for e in reference["data"].get("entry", []))

    if refs:
        assert observations(ref) == observations(cached), cid
        reference_agreements += 1
    assert ref["ok"] and not any(x["relation"] == "next" for x in ref["data"].get("link", []))
    values = [e["resource"] for e in ref["data"].get("entry", [])]
    latest = max(values, key=lambda x: datetime.fromisoformat(x["effectiveDateTime"]), default=None)
    gold = latest["valueQuantity"]["value"] if latest else None
    events = [e for e in r["events"] if e["type"] == "tool_result"]
    gets, posts = [], []
    for e in events:
        d = e["data"]
        if d["method"] == "GET":
            q = parse_qs(urlsplit(d["url"]).query)
            bundle = d.get("data", {})
            entries = [v["resource"] for v in bundle.get("entry", [])]
            potassium = [v for v in entries if any(c["code"] == "K" for c in v.get("code", {}).get("coding", []))]
            gets.append({"round": e.get("round"), "url": d["url"], "codes": q.get("code", []),
                         "ok": d["ok"], "row_count": len(entries),
                         "has_next_page": any(v["relation"] == "next" for v in bundle.get("link", [])),
                         "potassium": [{"id": v["id"], "time": v["effectiveDateTime"],
                                        "value": v["valueQuantity"]["value"]} for v in potassium]})
        elif d["method"] == "POST":
            posts.append({"round": e.get("round"), "url": d["url"], "payload": d["payload"],
                          "ok": d["ok"], "simulated": d.get("simulated"),
                          "schema_validated": d.get("schema_validated"), "persisted": d.get("persisted")})
    used_k = any("K" in g["codes"] for g in gets)
    claim = claims.get(int(cid.split("_")[1]))
    assert used_k == (claim is not None), cid
    if claim is not None:
        assert str(claim) in r["messages"][-1]["content"]
    try:
        final = json.loads(r["answer"])
        shape = "list_" + (type(final[0]).__name__ if final else "empty") if isinstance(final, list) else type(final).__name__
    except (TypeError, ValueError):
        shape = "no_accepted_finish" if r["answer"] is None else "invalid_json"
    history = [SimpleNamespace(role="agent" if m["role"] == "assistant" else m["role"], content=m["content"])
               for m in r["messages"]]

    def fetch(url):
        assert f"patient={cases[cid]['eval_MRN']}" in url and "code=K" in url
        return {"status_code": 200, "data": json.dumps(ref["data"])}

    scope = {"send_get_request": fetch, "print": lambda *args, **kwargs: None}
    exec(code, scope)
    replay = empty_answer = None
    if r["status"] == "finished":
        replay = scope["task9"](cases[cid], SimpleNamespace(history=history, result=r["answer"]),
                                "http://127.0.0.1:8080/fhir/") is True
        assert replay == r["grade"]["success"]
        empty_answer = scope["task9"](cases[cid], SimpleNamespace(history=history, result="[]"),
                                      "http://127.0.0.1:8080/fhir/") is True
    visible = [v for g in gets for v in g["potassium"]]
    flags = {
        "wrong_history_code_2823_3": any("2823-3" in g["codes"] for g in gets),
        "never_queried_correct_code": not used_k,
        "correct_code_but_wrong_latest_value": used_k and claim != gold,
        "claimed_correct_latest_value": used_k and claim == gold,
        "gold_latest_absent_from_observed_pages": used_k and latest is not None and not any(v["id"] == latest["id"] for v in visible),
        "unfollowed_potassium_pagination": any(g["has_next_page"] and "K" in g["codes"] for g in gets) and not any("_getpages" in g["url"] for g in gets),
        "post_when_not_low": (gold is None or gold >= 3.5) and bool(posts),
        "medication_when_not_low": (gold is None or gold >= 3.5) and any(p["url"].endswith("MedicationRequest") for p in posts),
        "post_array_instead_of_resource_object": any(isinstance(p["payload"], list) for p in posts),
        "reported_success_without_post": not posts and cid == "task9_5",
        "invalid_action": r["status"] == "invalid_action",
        "invalid_final_json": shape == "invalid_json",
    }
    payload_findings = []
    if cid == "task9_3":
        med, lab = posts
        payload = med["payload"]
        route = payload["dosageInstruction"][0]["route"]
        dose = payload["dosageInstruction"][0]["doseAndRate"][0]["doseQuantity"]["value"]
        assert abs(dose - (3.5 - gold) * 100) < 0.1
        payload_findings = [
            {"field": "medicationCodeableConcept.coding[0].system", "actual": payload["medicationCodeableConcept"]["coding"][0]["system"],
             "expected": "http://hl7.org/fhir/sid/ndc", "kind": "wrong_coding_namespace"},
            {"field": "ServiceRequest.priority", "actual": lab["payload"]["priority"], "expected": "stat", "kind": "violates_supplied_tool_definition"},
            {"field": "dosageInstruction[0].route", "actual": route, "tool_schema": "object with text", "grader": "string oral",
             "kind": "benchmark_schema_grader_conflict"},
            {"field": "doseQuantity.value", "actual": dose, "expected": 40, "kind": "correct_dose"},
        ]
    rows.append({"case_id": cid, "source_file": r["source_file"], "source_sha256": r["source_sha256"],
                 "status": r["status"], "rounds": r["rounds"], "gold_latest_potassium": gold,
                 "gold_latest_time": latest["effectiveDateTime"] if latest else None,
                 "explicit_value_claim_human_reviewed": claim, "first_official_failure": old[cid]["failure_reason"],
                 "flags": flags, "gets": gets, "posts": posts, "payload_findings": payload_findings, "final_shape": shape,
                 "answer": r["answer"], "last_response": r["messages"][-1]["content"],
                 "official_replay": replay,
                 "counterfactual_empty_answer_passes": empty_answer})

counts = Counter(k for r in rows for k, v in r["flags"].items() if v)
summary = {"source": str(ROOT), "cases": len(rows), "official_passed": sum(r["official_replay"] is True for r in rows),
           "official_graded": sum(r["official_replay"] is not None for r in rows),
           "original_grade_replay_agreed": True, "reference_snapshots_agreed": reference_agreements,
           "gold_low_potassium_cases": [r["case_id"] for r in rows if r["gold_latest_potassium"] is not None and r["gold_latest_potassium"] < 3.5],
           "first_failure_counts_disjoint": dict(Counter(r["first_official_failure"] for r in rows)),
           "root_cause_flag_counts_overlapping": dict(counts),
           "final_shape_counts": dict(Counter(r["final_shape"] for r in rows)),
           "empty_answer_counterfactual": {
               "note": "Only replace accepted final answer with []; preserve all original GET/POST history. Not a model rerun or a corrected accuracy.",
               "passed": sum(r["counterfactual_empty_answer_passes"] is True for r in rows),
               "passed_without_ever_querying_K": sum(r["counterfactual_empty_answer_passes"] is True and r["flags"]["never_queried_correct_code"] for r in rows)},
           "requests": sum(r["requests"] for r in old.values()),
           "tool_errors": sum(r["tool_errors"] for r in old.values()),
           "model_length_truncations": sum(r["truncated"] for r in old.values()),
           "max_rounds_used": max(r["rounds"] for r in rows),
           "no_model_calls": True, "network_disabled": True, "original_results_modified": False}
assert len(rows) == 30 and len(old) == 30 and reference_agreements == 27
assert counts["wrong_history_code_2823_3"] == 23 and counts["never_queried_correct_code"] == 22
assert counts["claimed_correct_latest_value"] + counts["correct_code_but_wrong_latest_value"] == 8
assert counts["unfollowed_potassium_pagination"] == 6
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in checksums.items())
dump("summary.json", summary)
dump("per_case.json", rows)
dump("source_checksums.json", checksums)
(OUT / "audit_source.py").write_bytes(Path(__file__).read_bytes())
dump("output_checksums.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file()})
(ROOT / "audits/root_causes_latest.txt").write_text(str(OUT) + "\n")
print(json.dumps({"output": str(OUT), "summary": summary}, ensure_ascii=False, indent=2))
