import json
from pathlib import Path

import pytest

from ama import medical_tools as medical
from ama.guideline_retrieval import classify

RECORDS = json.loads((Path(__file__).parent / "fixtures/guideline_retrieval/observed_false_positives_20261028.json").read_text())


@pytest.mark.parametrize("record", RECORDS, ids=[r["pmid"] for r in RECORDS])
def test_observed_studies_about_guidelines_are_not_guidelines(record):
    kind, basis = classify(record["title"], record["pub_type"])
    assert kind == "other", record["title"]
    assert basis


def test_search_excludes_observed_distractors_but_preserves_the_actual_guideline(monkeypatch, tmp_path):
    index = tmp_path / "empty.json"
    index.write_text("[]")
    monkeypatch.setenv("AMA_GUIDELINES_PATH", str(index))
    rows = [{"pmid": r["pmid"], "source": "MED" if r["pmid"] else "PPR",
             "id": r["pmid"] or "preprint-fixture", "title": r["title"], "pubYear": "2024",
             "pubTypeList": {"pubType": r["pub_type"]}} for r in RECORDS]
    rows.append({"pmid": "33153472", "title": "2020 World Society of Emergency Surgery updated guidelines for the diagnosis and treatment of acute calculus cholecystitis.",
                 "pubYear": "2020", "pubTypeList": {"pubType": ["Practice Guideline"]}, "pmcid": "PMC7643471"})
    monkeypatch.setattr(medical, "_get", lambda url: json.dumps({"resultList": {"result": rows}}))
    result = medical.guideline_search("acute cholecystitis", max_results=10, include_fulltext=False)
    assert [r["pmid"] for r in result] == ["33153472"]
    assert result[0]["pmcid"] == "PMC7643471"
