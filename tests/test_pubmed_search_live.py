"""Real registered-tool tests with reference publications, no model calls.

Enable with RUN_PUBMED_LIVE_TESTS=1 (or RUN_MEDICAL_TOOLS_LIVE_TESTS=1).
Reference identities and over-constrained queries were checked on 2026-10-28.
PubMed ranking/indexing can change: references must occur within retmax, not
necessarily at rank one. A failure must be inspected, never converted to a skip.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import pytest

from ama.tools import load_tools


REPO = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.api, pytest.mark.skipif(
    os.environ.get("RUN_PUBMED_LIVE_TESTS") != "1"
    and os.environ.get("RUN_MEDICAL_TOOLS_LIVE_TESTS") != "1",
    reason="Set RUN_PUBMED_LIVE_TESTS=1 to call the real NCBI API; no LLM/key required",
)]

HEART_FAILURE = "empagliflozin heart failure preserved ejection fraction"
STRICT_TRIAL = (
    "psoriasis[Title/Abstract] AND (biologic*[Title/Abstract] OR bimekizumab[Title/Abstract] "
    "OR secukinumab[Title/Abstract]) AND randomized controlled trial[Publication Type] "
    "NOT review[Publication Type]"
)
FOCUSED_CHOLECYSTITIS = (
    'cholecystitis[Title] AND choledocholithiasis[Title] '
    'AND ("liver enzymes"[Title/Abstract] OR hepatocellular[Title/Abstract])'
)
COMPARISON_SENTENCE = (
    "acute cholecystitis vs acute hepatitis laboratory differentiation ALT AST bilirubin"
)
THRESHOLD_SENTENCE = (
    "acute cholecystitis markedly elevated ALT AST >200 without choledocholithiasis"
)


@pytest.fixture
def pubmed_probe(monkeypatch, request):
    """Observe real NCBI responses without replacing them or calling a model."""
    tool = next(t for t in load_tools(REPO / "src/ama/medical_tools.py") if t.name == "pubmed_search")
    namespace = tool.handler.__globals__
    original = namespace["_ncbi"]
    report = {"tested_at": datetime.now(timezone.utc).isoformat(), "test": request.node.name,
              "tool_description": tool.description, "requests": [], "publication_types": {},
              "source_abstract_available": {}}

    def capture(endpoint, **params):
        started = time.monotonic()
        record = {"endpoint": endpoint}
        try:
            raw = original(endpoint, **params)
            if endpoint == "esearch":
                search = json.loads(raw).get("esearchresult", {})
                record.update({key: search.get(key) for key in (
                    "count", "idlist", "querytranslation", "warninglist", "errorlist")})
            elif endpoint == "efetch":
                for article in ET.fromstring(raw).findall(".//PubmedArticle"):
                    pmid = article.findtext("./MedlineCitation/PMID")
                    report["publication_types"][pmid] = [node.text for node in article.findall(
                        "./MedlineCitation/Article/PublicationTypeList/PublicationType")]
                    report["source_abstract_available"][pmid] = any(
                        "".join(node.itertext()).strip() for node in article.findall(
                            "./MedlineCitation/Article/Abstract/AbstractText"))
            return raw
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            record["seconds"] = round(time.monotonic() - started, 3)
            report["requests"].append(record)

    monkeypatch.setitem(namespace, "_ncbi", capture)

    def invoke(query, *, abstract=True, retmax=3):
        arguments = {"query": query, "retmax": retmax, "abstract": abstract}
        report["arguments"] = arguments
        started = time.monotonic()
        try:
            result = json.loads(tool.invoke(json.dumps(arguments, ensure_ascii=False)).text)
            report["results"] = result
            return result
        finally:
            report["seconds"] = round(time.monotonic() - started, 3)

    yield invoke, report

    # Public queries/results only: never save request URLs/headers or environment keys.
    output = REPO / "tmp/pubmed-live"
    output.mkdir(parents=True, exist_ok=True)
    filename = re.sub(r"[^A-Za-z0-9_-]", "_", request.node.name) + ".json"
    (output / filename).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


@pytest.mark.parametrize("query,expected,abstract", [
    pytest.param(HEART_FAILURE, {
        "pmid": "34449189", "doi": "10.1056/NEJMoa2107038", "year": "2021",
        "title": "Empagliflozin in Heart Failure with a Preserved Ejection Fraction.",
    }, True, id="heart-failure-reference"),
    pytest.param("appendicitis ultrasound computed tomography diagnosis", {
        "pmid": "36130469", "doi": "10.1016/j.radi.2022.08.012", "year": "2022",
        "title": "Diagnostic accuracy of computed tomography and ultrasound for the diagnosis of acute appendicitis: A systematic review and meta-analysis.",
    }, True, id="appendicitis-imaging-reference"),
    pytest.param(STRICT_TRIAL, [
        {"pmid": "33549193", "doi": "10.1016/S0140-6736(21)00125-2", "year": "2021",
         "title": "Bimekizumab versus ustekinumab for the treatment of moderate to severe plaque psoriasis (BE VIVID): efficacy and safety from a 52-week, multicentre, double-blind, active comparator and placebo controlled phase 3 trial."},
        {"pmid": "33549192", "doi": "10.1016/S0140-6736(21)00126-4", "year": "2021",
         "title": "Bimekizumab efficacy and safety in moderate to severe plaque psoriasis (BE READY): a multicentre, double-blind, placebo-controlled, randomised withdrawal phase 3 trial."},
        {"pmid": "35551962", "doi": "10.1016/j.jaad.2022.04.060", "year": "2023",
         "title": "Secukinumab improves mild-to-moderate psoriasis: A randomized, placebo-controlled exploratory clinical trial.",
         "abstract": ""},  # NCBI XML for this reference contains no AbstractText.
    ], True, id="psoriasis-rct-filter"),
    pytest.param("acute pancreatitis[Title] AND guideline[Publication Type] AND 2020:2026[dp]", {
        "pmid": "38857482", "doi": "10.14309/ajg.0000000000002645", "year": "2024",
        "title": "American College of Gastroenterology Guidelines: Management of Acute Pancreatitis.",
    }, True, id="pancreatitis-date-and-type-filter"),
    pytest.param(FOCUSED_CHOLECYSTITIS, {
        "pmid": "24518492", "doi": "10.1097/MEG.0000000000000053", "year": "2014",
        "title": "Clinical characteristics of acute cholecystitis with elevated liver enzymes not associated with choledocholithiasis.",
    }, True, id="colleague-focused-query-reference"),
    pytest.param(HEART_FAILURE, {
        "pmid": "34449189", "doi": "10.1056/NEJMoa2107038", "year": "2021",
        "title": "Empagliflozin in Heart Failure with a Preserved Ejection Fraction.",
    }, False, id="metadata-only-reference"),
])
def test_pubmed_live_finds_expected_publication(pubmed_probe, query, expected, abstract):
    invoke, report = pubmed_probe
    report["expected"] = expected
    rows = invoke(query, abstract=abstract)
    assert isinstance(rows, list) and 1 <= len(rows) <= 3, rows
    assert len({r["pmid"] for r in rows}) == len(rows)
    for row in rows:
        assert re.fullmatch(r"[1-9]\d*", row["pmid"])
        assert row["title"] and row["journal"]
        assert row["url"] == f"https://pubmed.ncbi.nlm.nih.gov/{row['pmid']}/"
        if row["pmcid"]:
            assert row["fulltext_url"] == f"https://europepmc.org/articles/{row['pmcid']}"
    # A broad RCT query may rank different valid trials first across requests.
    # Its reference pool was checked before the test; all returned publications
    # must additionally satisfy the real XML publication-type constraints below.
    expected_records = expected if isinstance(expected, list) else [expected]
    expected_by_id = {r["pmid"]: r for r in expected_records}
    references = [r for r in rows if r["pmid"] in expected_by_id]
    assert references, {"expected_pmids": sorted(expected_by_id),
                        "returned": [(r["pmid"], r["title"]) for r in rows]}
    for reference in references:
        fields = expected_by_id[reference["pmid"]]
        assert {key: reference[key] for key in fields} == fields
    if abstract:
        for reference in references:
            if expected_by_id[reference["pmid"]].get("abstract") == "":
                assert report["source_abstract_available"][reference["pmid"]] is False
            else:
                assert len(reference["abstract"]) > 200, "Expected the real reference abstract, not metadata fallback"
                assert report["source_abstract_available"][reference["pmid"]] is True
        assert all(r["abstract_truncated"] is False for r in references)
        assert [r["endpoint"] for r in report["requests"]] == ["esearch", "efetch"]
    else:
        assert all(row["abstract"] == "" for row in rows)
        assert [r["endpoint"] for r in report["requests"]] == ["esearch", "esummary"]
    if query == STRICT_TRIAL:
        assert all("Randomized Controlled Trial" in report["publication_types"][r["pmid"]]
                   for r in rows), report["publication_types"]
        assert all("Review" not in report["publication_types"][r["pmid"]] for r in rows)
    if "2020:2026[dp]" in query:
        assert all(2020 <= int(r["year"]) <= 2026 for r in rows)
        assert all("acute pancreatitis" in r["title"].casefold() for r in rows)


@pytest.mark.parametrize("query", [
    pytest.param(COMPARISON_SENTENCE, id="colleague-overconstrained-comparison"),
    pytest.param(THRESHOLD_SENTENCE, id="colleague-unsupported-numeric-negation"),
    pytest.param("急性胰腺炎 诊断 指南", id="chinese-not-translated"),
    pytest.param("zzqvnonexistentmedtopic839271", id="nonexistent-negative-control"),
])
def test_pubmed_live_known_empty_queries_are_not_transport_errors(pubmed_probe, query):
    invoke, report = pubmed_probe
    report["expected"] = {"results": [], "source_count": "0", "checked_at": "2026-10-28"}
    rows = invoke(query)
    assert rows == [], rows
    assert len(report["requests"]) == 1, "Empty search should not request metadata/abstracts"
    search = report["requests"][0]
    assert search["endpoint"] == "esearch" and search["count"] == "0"
    assert search["idlist"] == [] and "error" not in search
    if query == COMPARISON_SENTENCE:
        assert '"vs"[All Fields]' in search["querytranslation"]
    if query == THRESHOLD_SENTENCE:
        assert "without" in search["warninglist"]["phrasesignored"]
        assert '"200"[All Fields]' in search["querytranslation"]
