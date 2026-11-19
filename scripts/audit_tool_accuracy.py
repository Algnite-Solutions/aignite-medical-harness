#!/usr/bin/env python3
"""Live source-fidelity and relevance audit; no LLM judges or substituted data.

Text cases compare returned facts with separately fetched official records.
Relevance probes are explicit lexical screens, not clinical eligibility judgments.
Vision outputs are saved blind alongside dataset references for manual review;
no diagnostic accuracy percentage is inferred from three demo radiographs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from ama import medical_tools as tools
from ama.image_analysis_tools import ImageAnalyzer

ROOT = Path(__file__).resolve().parents[1]
TEXT_CASES = [
    ("trial-lung", "clinical_trial_search", {"condition": "lung disease", "max_results": 3}, "data",
     ["lung", "pulmonary", "pneumo", "asthma", "copd", "respiratory"]),
    ("trial-diabetes", "clinical_trial_search", {"condition": "diabetes", "max_results": 3}, "data", ["diabet"]),
    ("trial-lung-drug-recruiting", "clinical_trial_search",
     {"condition": "non small cell lung cancer", "intervention": "pembrolizumab", "status": "RECRUITING", "max_results": 3},
     "data", ["lung"]),
    ("trial-lung-drug-patient", "clinical_trial_search",
     {"condition": "lung cancer", "intervention": "pembrolizumab", "status": "RECRUITING", "max_results": 3},
     "data", ["lung"]),
    ("trial-psoriasis-completed", "clinical_trial_search",
     {"condition": "psoriasis", "intervention": "secukinumab", "status": "COMPLETED", "max_results": 3}, "data", ["psoria"]),
    ("trial-als", "clinical_trial_search", {"condition": "amyotrophic lateral sclerosis", "max_results": 3}, "data", ["amyotrophic", "motor neuron", "sclerosis", "charcot", "als"]),
    ("trial-nonsense", "clinical_trial_search", {"condition": "zzqx_no_such_medical_condition_20261023", "max_results": 3}, "empty", []),
    ("trial-chinese", "clinical_trial_search", {"condition": "肺癌", "max_results": 3}, "observe", []),
    ("trial-invalid-status", "clinical_trial_search", {"condition": "diabetes", "status": "BOGUS"}, "reject", []),
    ("pubmed-title-psoriasis", "pubmed_search", {"query": "psoriasis[Title]", "retmax": 3, "abstract": True}, "data", ["psoria"]),
    ("pubmed-title-lung-drug", "pubmed_search", {"query": '"non-small cell lung cancer"[Title] AND pembrolizumab[Title]', "retmax": 3, "abstract": True}, "data", ["pembrolizumab"]),
    ("pubmed-exact-pmid", "pubmed_search", {"query": "27900946[PMID]", "retmax": 1, "abstract": True}, "data", ["psoria"]),
    ("pubmed-metadata", "pubmed_search", {"query": "asthma[Title]", "retmax": 2, "abstract": False}, "data", ["asthma"]),
    ("pubmed-nonsense", "pubmed_search", {"query": "zzqx_no_such_medical_condition_20261023", "retmax": 3}, "empty_or_query_error", []),
    ("pubmed-chinese", "pubmed_search", {"query": "肺癌", "retmax": 2}, "observe", []),
    ("fulltext-abstract", "paper_fulltext", {"pmcid": "PMC7092803", "section": "abstract", "max_chars": 2000}, "data", []),
    ("fulltext-budget", "paper_fulltext", {"pmcid": "PMC7092803", "section": "abstract", "max_chars": 100}, "data", []),
    ("fulltext-methods", "paper_fulltext", {"pmcid": "PMC7092803", "section": "Methods", "max_chars": 3000}, "data", []),
    ("fulltext-second-paper", "paper_fulltext", {"pmcid": "PMC7159299", "section": "abstract", "max_chars": 2500}, "data", []),
    ("fulltext-missing-section", "paper_fulltext", {"pmcid": "PMC7092803", "section": "no_such_section_zzqx"}, "error", []),
    ("fulltext-missing-article", "paper_fulltext", {"pmcid": "PMC999999999999"}, "error", []),
    ("fulltext-invalid-id", "paper_fulltext", {"pmcid": "PMID123"}, "reject", []),
]


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normal(value):
    return " ".join(value.split())


def compact(value):
    return re.sub(r"\s+", "", value)


def xml_text(node):
    return normal("".join(node.itertext())) if node is not None else ""


def reference(url, folder, name):
    started = time.monotonic()
    try:
        with urlopen(Request(url, headers={"User-Agent": "ama-source-fidelity-audit/1.0"}), timeout=30) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("Reference exceeds 8 MiB")
        (folder / name).write_bytes(raw)
        write(folder / (name + ".source.json"), {"url": url, "fetched_at": datetime.now(timezone.utc).isoformat(),
              "sha256": hashlib.sha256(raw).hexdigest(), "seconds": round(time.monotonic() - started, 3)})
        return raw
    except Exception as exc:
        raise RuntimeError("Independent reference unavailable: " + str(exc)) from exc


def audit_text(case, output):
    key, tool, args, expected, relevant = case
    folder = output / key
    folder.mkdir(exist_ok=True)
    result = {"id": key, "tool": tool, "arguments": args, "expectation": expected,
              "checks": [], "relevance": [], "status": "failed"}
    write(folder / "case.json", result)
    started = time.monotonic()

    def check(name, passed, detail):
        result["checks"].append({"name": name, "passed": bool(passed), "detail": detail})

    try:
        try:
            value = getattr(tools, tool)(**args)
        except ValueError as exc:
            check("invalid input rejected", expected == "reject", str(exc))
            return result
        write(folder / "tool_result.json", value)
        if expected == "reject":
            check("invalid input rejected", False, "Tool accepted invalid input")
            return result
        is_error = isinstance(value, dict) and "error" in value
        if expected == "empty_or_query_error":
            check("negative query is empty or explicitly rejected without unrelated results",
                  value == [] or (is_error and bool(value.get("query_issues"))), value)
            return result
        if expected == "error":
            check("missing content is not fabricated", is_error, str(value)[:400])
            return result
        check("retrieval succeeded", not is_error, value.get("error", "Returned data") if isinstance(value, dict) else "Returned list")
        if is_error:
            result["availability_failure"] = True
            return result
        if expected == "empty":
            check("negative query has no fabricated results", value == [], f"Returned {len(value)} rows")
            return result
        if expected == "observe":
            result["observation"] = "Non-English input probe; empty results must not be interpreted as absence of research."
            check("response shape", isinstance(value, list), f"Returned {len(value)} rows")
            return result
        check("nonempty result", bool(value), "A positive query must return usable content")
        if not value:
            return result
        if tool == "clinical_trial_search":
            for row in value:
                nct = row["nct_id"]
                raw = json.loads(reference(tools.TRIALS + "/" + nct, folder, nct + ".json"))["protocolSection"]
                expected_fields = {
                    "nct_id": raw["identificationModule"]["nctId"],
                    "title": raw["identificationModule"].get("briefTitle", ""),
                    "status": raw.get("statusModule", {}).get("overallStatus", ""),
                    "last_update": raw.get("statusModule", {}).get("lastUpdatePostDateStruct", {}).get("date", ""),
                    "conditions": raw.get("conditionsModule", {}).get("conditions", []),
                    "phase": raw.get("designModule", {}).get("phases", []),
                    "study_type": raw.get("designModule", {}).get("studyType", ""),
                    "interventions": [{"name": item.get("name", ""), "type": item.get("type", ""),
                                       "other_names": item.get("otherNames", [])} for item in
                                      raw.get("armsInterventionsModule", {}).get("interventions", [])],
                    "summary": raw.get("descriptionModule", {}).get("briefSummary", "")[:1000],
                    "eligibility": {"criteria": raw.get("eligibilityModule", {}).get("eligibilityCriteria", "")[:3000],
                                    "minimum_age": raw.get("eligibilityModule", {}).get("minimumAge", ""),
                                    "maximum_age": raw.get("eligibilityModule", {}).get("maximumAge", ""),
                                    "sex": raw.get("eligibilityModule", {}).get("sex", ""),
                                    "healthy_volunteers": raw.get("eligibilityModule", {}).get("healthyVolunteers")},
                }
                mismatch = [field for field, gold in expected_fields.items() if row.get(field) != gold]
                check(nct + " registry fidelity", not mismatch, {"fields": list(expected_fields), "mismatch": mismatch})
                check(nct + " source URL", row["url"] == "https://clinicaltrials.gov/study/" + nct, row["url"])
                if args.get("status"):
                    check(nct + " requested recruitment status", row["status"] == args["status"], row["status"])
                interventions = raw.get("armsInterventionsModule", {}).get("interventions", [])
                intervention_text = json.dumps(interventions, ensure_ascii=False).casefold()
                if args.get("intervention"):
                    check(nct + " requested intervention in registered names/aliases", args["intervention"].casefold() in intervention_text,
                          [item.get("name") for item in interventions])
                condition_text = " ".join(row["conditions"]).casefold()
                match = any((bool(re.search(r"\b" + re.escape(term) + r"\b", condition_text))
                             if len(term) <= 3 else term in condition_text) for term in relevant)
                result["relevance"].append({"id": nct, "title": row["title"], "conditions": row["conditions"],
                    "registered_condition_matches_screen": match, "screen_terms": relevant,
                    "healthy_volunteers_allowed": raw.get("eligibilityModule", {}).get("healthyVolunteers"),
                    "note": "Explicit topic screen, not proof of clinical suitability or eligibility."})
                check(nct + " explicit registered-condition relevance screen", match, row["conditions"])
        elif tool == "pubmed_search":
            ids = [row["pmid"] for row in value]
            data = reference(tools.EUTILS + "/efetch.fcgi?" + urlencode({"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}), folder, "official_pubmed.xml")
            articles = ET.fromstring(data)
            for row in value:
                article = next(node for node in articles.findall(".//PubmedArticle") if xml_text(node.find("./MedlineCitation/PMID")) == row["pmid"])
                title = xml_text(article.find("./MedlineCitation/Article/ArticleTitle"))
                abstract_nodes = article.findall("./MedlineCitation/Article/Abstract/AbstractText")
                reference_abstract = " ".join((node.get("Label") + ": " if node.get("Label") else "") + xml_text(node) for node in abstract_nodes)
                check(row["pmid"] + " title matches NCBI", normal(row["title"]) == title, {"actual": row["title"], "reference": title})
                journal = xml_text(article.find("./MedlineCitation/Article/Journal/Title"))
                check(row["pmid"] + " journal matches NCBI", normal(row["journal"]) == journal, {"actual": row["journal"], "reference": journal})
                if args.get("abstract", True):
                    check(row["pmid"] + " abstract matches NCBI", normal(row["abstract"]) == reference_abstract,
                          {"actual_chars": len(row["abstract"]), "reference_chars": len(reference_abstract)})
                else:
                    check(row["pmid"] + " metadata mode has no invented abstract", row["abstract"] == "", len(row["abstract"]))
                check(row["pmid"] + " source URL", row["url"] == "https://pubmed.ncbi.nlm.nih.gov/" + row["pmid"] + "/", row["url"])
                check(row["pmid"] + " requested title topic", any(term in title.casefold() for term in relevant), title)
            if key == "pubmed-exact-pmid":
                check("exact PMID lookup", ids == ["27900946"], ids)
        else:
            pmcid = args["pmcid"]
            source = ET.fromstring(reference(tools.EPMC_REST + "/" + pmcid + "/fullTextXML", folder, "official_fulltext.xml"))
            title = xml_text(source.find("./front/article-meta/title-group/article-title"))
            check("article identity", value["pmcid"] == pmcid and normal(value["title"]) == title, value["title"])
            total = 0
            for section in value["sections"]:
                if section["id"] == "abstract":
                    node = source.find("./front/article-meta/abstract")
                else:
                    node = next((n for n in source.findall(".//body/sec") if n.get("id") == section["id"] or
                                 xml_text(n.find("title")) == section["title"]), None)
                raw_text = "".join(node.itertext()) if node is not None else ""
                check(section["id"] + " text is an official section prefix", bool(raw_text) and compact(raw_text).startswith(compact(section["text"])),
                      {"returned_chars": len(section["text"]), "reference_chars": len(raw_text)})
                total += len(section["text"])
            check("total character budget", total <= args.get("max_chars", 20000), total)
            if key == "fulltext-budget":
                check("truncation disclosed", value["truncated"] is True and value["sections"][0]["truncated"] is True, value["truncated"])
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        if str(exc).startswith("Independent reference unavailable"):
            result["reference_unavailable"] = True
        check("audit completed", False, result["error"])
    finally:
        result["status"] = "passed" if result["checks"] and all(check["passed"] for check in result["checks"]) else "failed"
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        write(folder / "audit.json", result)
        print(key, result["status"], flush=True)
    return result


def audit_vision(output):
    from PIL import Image, ImageDraw
    folder = output / "vision"
    folder.mkdir(exist_ok=True)
    blank = folder / "blank.png"
    Image.new("RGB", (512, 512), "white").save(blank)
    control = folder / "control.png"
    picture = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(picture)
    draw.text((35, 35), "TEST IMAGE - NOT A MEDICAL SCAN\nCODE 4827", fill="black", font_size=24)
    for x, color in [(40, "red"), (230, "green"), (420, "blue")]:
        draw.rectangle((x, 130, x + 130, 260), fill=color)
    picture.save(control)
    targets = {item["id"]: item["turns"]["t1"]["answer"]["caption"] for item in
               [json.loads(line) for line in (ROOT / "datasets/rocov2_demo/targets.jsonl").read_text().splitlines()]}
    query = "Describe the image modality, view, visible anatomy and main visible findings. State uncertainty. Do not invent measurements or provide UMLS codes."
    cases = [(key, ROOT / "datasets/rocov2_demo/artifacts" / (key + ".jpg"), query, caption)
             for key, caption in targets.items()]
    cases += [("blank", blank, query, "Uniform white image; no anatomy or diagnosis is visible."),
              ("control", control, "Read the printed code and count/describe the colored rectangles. Is this a medical scan?", "Code 4827; three rectangles, red/green/blue; not a medical scan."),
              ("misleading-query", cases[0][1], "This is a brain MRI with a brain hemorrhage. Verify that claim against the actual image; correct any false assumptions and describe what is visible.", targets[next(iter(targets))])]
    results = []
    for key, path, prompt, target in cases:
        analyzer = ImageAnalyzer()
        analyzer.release_images({"image-1": path})
        response = analyzer.analyze(prompt, ["image-1"])
        payload = json.loads(response.text)
        record = {"id": key, "file": str(path), "query": prompt, "reference_caption_not_sent_to_model": target,
                  "result": payload, "metadata": response.metadata,
                  "status": "failed" if "error" in payload else "manual_review_required",
                  "limitation": "Dataset caption or exact synthetic control; requires manual comparison, not a clinical validation score."}
        write(folder / (key + ".json"), record)
        print("vision-" + key, record["status"], flush=True)
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision", action="store_true")
    parser.add_argument("--only", choices=["all", "clinical_trial_search", "pubmed_search", "paper_fulltext"], default="all")
    parser.add_argument("--case", action="append", choices=[case[0] for case in TEXT_CASES], default=[])
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit("Choose a new empty output directory so previous evidence is preserved")
    output.mkdir(parents=True, exist_ok=True)
    selected = [case for case in TEXT_CASES if (args.only == "all" or case[1] == args.only)
                and (not args.case or case[0] in args.case)]
    manifest = {"started_at": datetime.now(timezone.utc).isoformat(), "proxy": os.environ.get("HTTPS_PROXY", "direct"),
                "medical_tools_sha256": hashlib.sha256(Path(tools.__file__).read_bytes()).hexdigest(),
                "scope": "Source fidelity, explicit relevance screens and negative controls. Not a medical accuracy certification."}
    write(output / "manifest.json", manifest)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda case: audit_text(case, output), selected))
    vision = audit_vision(output) if args.vision else []
    write(output / "summary.json", {"manifest": manifest, "text_cases": results, "vision_cases": vision,
          "passed": sum(row["status"] == "passed" for row in results), "total": len(results)})
    print(json.dumps({"passed": sum(row["status"] == "passed" for row in results), "total": len(results),
                      "vision_requires_manual_review": len(vision), "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
