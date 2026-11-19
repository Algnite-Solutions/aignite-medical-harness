import json
from email.message import Message
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from ama import medical_tools as medical
from ama.agent import Agent
from ama.tools import load_tools
from tests.support.fakes import FakeModel, call, calls


ARTICLE = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID Version="1">123</PMID>
<Article><Journal><Title>Test Journal</Title><JournalIssue><PubDate>
<MedlineDate>2024 Jan-Feb</MedlineDate></PubDate></JournalIssue></Journal>
<ArticleTitle>Kidney <i>disease</i> &amp; care</ArticleTitle><Abstract>
<AbstractText Label="METHODS">A <b>trial</b>.</AbstractText>
<AbstractText Label="RESULTS">Improved outcomes.</AbstractText>
</Abstract></Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def ncbi_responses(monkeypatch, *, fetch=ARTICLE, ids=None):
    requests = []

    def get(url):
        requests.append(url)
        endpoint = urlsplit(url).path.rsplit("/", 1)[1]
        if endpoint == "esearch.fcgi":
            return json.dumps({"esearchresult": {"idlist": ["123"] if ids is None else ids}})
        if endpoint == "efetch.fcgi":
            if isinstance(fetch, Exception):
                raise fetch
            return fetch
        return json.dumps({"result": {"123": {"title": "Summary <i>title</i>",
                                               "fulljournalname": "Journal", "pubdate": "2024 Jan"}}})

    monkeypatch.setattr(medical, "_get", get)
    monkeypatch.setattr(medical.time, "sleep", lambda _: None)
    return requests


@pytest.mark.parametrize("summary_only", [False, True])
def test_pubmed_preserves_source_identifiers_for_followup_fulltext(monkeypatch, summary_only):
    xml = ARTICLE.replace('</PubmedArticle>', '<PubmedData><ArticleIdList>'
        '<ArticleId IdType="pubmed">123</ArticleId><ArticleId IdType="pmc">PMC456</ArticleId>'
        '<ArticleId IdType="doi">10.1000/test</ArticleId></ArticleIdList></PubmedData></PubmedArticle>')
    ncbi_responses(monkeypatch, fetch=xml)
    original_get = medical._get
    def get(url):
        if 'esummary.fcgi' in url:
            return json.dumps({'result': {'123': {'title': 'Article', 'articleids': [
                {'idtype': 'pubmed', 'value': '123'}, {'idtype': 'pmc', 'value': 'PMC456'},
                {'idtype': 'doi', 'value': '10.1000/test'}]}}})
        return original_get(url)
    monkeypatch.setattr(medical, '_get', get)
    result = medical.pubmed_search('kidney', abstract=not summary_only)[0]
    assert result['pmid'] == '123'
    assert result['pmcid'] == 'PMC456' and result['doi'] == '10.1000/test'


def test_pubmed_does_not_make_a_pmcid_from_a_pmid(monkeypatch):
    xml = ARTICLE.replace('</PubmedArticle>', '<PubmedData><ArticleIdList>'
        '<ArticleId IdType="pmc">123</ArticleId></ArticleIdList></PubmedData></PubmedArticle>')
    ncbi_responses(monkeypatch, fetch=xml)
    assert 'pmcid' not in medical.pubmed_search('kidney')[0]


@pytest.mark.parametrize('failure', [medical.RetrievalError('Remote server returned HTTP 502', retryable=True),
                                   '{"error":"API rate limit exceeded"}'])
def test_ncbi_retries_the_same_request_after_a_transient_failure(monkeypatch, failure):
    urls = []
    def get(url):
        urls.append(url)
        if len(urls) == 1:
            if isinstance(failure, Exception): raise failure
            return failure
        return '{"esearchresult":{"idlist":[]}}'
    monkeypatch.setattr(medical, '_get', get)
    monkeypatch.setattr(medical.time, 'sleep', lambda _: None)
    assert medical.pubmed_search('kidney') == []
    assert len(urls) == 2 and urls[0] == urls[1]


@pytest.mark.parametrize('retryable,expected_attempts', [(True, 2), (False, 1)])
def test_pubmed_reports_sanitized_request_cause_and_bounds_retries(monkeypatch, retryable, expected_attempts):
    urls = []
    def get(url):
        urls.append(url)
        raise medical.RetrievalError('Remote server returned HTTP 503' if retryable else
                                     'Remote server returned HTTP 403', retryable=retryable)
    monkeypatch.setattr(medical, '_get', get)
    monkeypatch.setattr(medical.time, 'sleep', lambda _: None)
    monkeypatch.setenv('NCBI_API_KEY', 'secret-do-not-log')
    result = medical.pubmed_search('kidney')
    assert len(urls) == expected_attempts
    assert result['retryable'] is retryable and 'HTTP' in result['detail']
    assert 'search request failed' in result['error']
    assert 'secret-do-not-log' not in json.dumps(result)


def test_pubmed_query_escaping_abstracts_and_caller_identity(monkeypatch):
    requests = ncbi_responses(monkeypatch)
    monkeypatch.setenv("NCBI_EMAIL", "test@example.org")
    monkeypatch.setenv("NCBI_API_KEY", "test-key")
    query = 'kidney AND ("2020"[dp] : "2026"[dp]) & SGLT2'
    result = medical.pubmed_search(query, retmax=2)
    assert result == [{"pmid": "123", "title": "Kidney disease & care", "journal": "Test Journal",
                       "year": "2024", "abstract": "METHODS: A trial. RESULTS: Improved outcomes.",
                       "url": "https://pubmed.ncbi.nlm.nih.gov/123/"}]
    params = parse_qs(urlsplit(requests[0]).query)
    assert params["term"] == [query]
    assert params["email"] == ["test@example.org"] and params["api_key"] == ["test-key"]
    assert params["sort"] == ["relevance"] and params["retmax"] == ["2"]


@pytest.mark.parametrize("fetch", ["<broken", "<PubmedArticleSet/>", ValueError("offline")])
def test_pubmed_falls_back_to_summary(monkeypatch, fetch):
    requests = ncbi_responses(monkeypatch, fetch=fetch)
    result = medical.pubmed_search("kidney")
    assert result[0]["abstract"] == "" and result[0]["title"] == "Summary title"
    assert "esummary.fcgi" in requests[-1]


def test_pubmed_no_abstract_skips_fetch_and_empty_search_stops(monkeypatch):
    requests = ncbi_responses(monkeypatch)
    assert medical.pubmed_search("kidney", abstract=False)[0]["abstract"] == ""
    assert len(requests) == 2 and not any("efetch" in url for url in requests)
    requests = ncbi_responses(monkeypatch, ids=[])
    assert medical.pubmed_search("no matches") == [] and len(requests) == 1


def test_pubmed_unavailable_is_distinct_from_empty_results(monkeypatch):
    monkeypatch.setattr(medical, "_ncbi", lambda *args, **kwargs: '{"error":"rate limit"}')
    assert "error" in medical.pubmed_search("kidney")


def test_pubmed_does_not_silently_return_results_for_ignored_query_terms(monkeypatch):
    calls = []

    def ncbi(endpoint, **kwargs):
        calls.append(endpoint)
        return json.dumps({"esearchresult": {"idlist": ["123"],
            "errorlist": {"phrasesnotfound": ["unknown_term"]},
            "querytranslation": '"medical condition"[All Fields]'}})

    monkeypatch.setattr(medical, "_ncbi", ncbi)
    result = medical.pubmed_search("unknown_term medical condition")
    assert "ignored or rejected" in result["error"]
    assert result["query_issues"]["phrasesnotfound"] == ["unknown_term"]
    assert calls == ["esearch"]


def test_ncbi_rate_limit_applies_to_each_request(monkeypatch):
    sleeps = []
    monkeypatch.delenv("NCBI_API_KEY", raising=False)
    monkeypatch.setattr(medical.retrieval_state, "ncbi_last", 10.0)
    monkeypatch.setattr(medical.time, "monotonic", lambda: 10.1)
    monkeypatch.setattr(medical.time, "sleep", sleeps.append)
    monkeypatch.setattr(medical, "_get", lambda url: "ok")
    medical._ncbi("esearch", term="test")
    assert sleeps[0] == pytest.approx(0.25)
    monkeypatch.setenv("NCBI_API_KEY", "key")
    medical._ncbi("efetch", id="123")
    assert sleeps[1] == pytest.approx(0.11)


def test_offline_guidelines_never_access_network(monkeypatch):
    monkeypatch.delenv("AMA_GUIDELINES_PATH", raising=False)
    monkeypatch.setattr(medical, "_get", lambda url: pytest.fail("offline search made a network request"))
    results = medical.guideline_search("CKD SGLT2", live=False)
    assert results and all(row["source"] == "local_index" for row in results)
    assert results[0]["org"] == "KDIGO" and results[0]["key_points"]
    assert medical.guideline_search("unrelated-condition-xyz", live=False) == []


def test_guideline_live_mapping_and_query(monkeypatch, tmp_path):
    index = tmp_path / "guidelines.json"
    index.write_text("[]", encoding="utf-8")
    monkeypatch.setenv("AMA_GUIDELINES_PATH", str(index))
    urls = []

    def get(url):
        urls.append(url)
        return json.dumps({"resultList": {"result": [
            {"pmid": "123", "title": "A <i>guideline</i>", "pubYear": "2024",
             "journalInfo": {"journal": {"title": "Journal"}}, "pubTypeList": {"pubType": ["Guideline"]},
             "abstractText": "<p>Evidence &amp; care</p>"},
            {"source": "PMC", "id": "PMC999", "doi": "10.1/test", "title": "Another guideline"}]}})

    monkeypatch.setattr(medical, "_get", get)
    result = medical.guideline_search("chronic kidney disease SGLT2", max_results=3)
    params = parse_qs(urlsplit(urls[0]).query)
    assert params["query"] == ['(chronic kidney disease SGLT2) AND (PUB_TYPE:"guideline")']
    assert params["resultType"] == ["core"] and params["sort"] == ["CITED desc"]
    assert result[0]["abstract"] == "Evidence & care" and result[0]["org"] == "Journal"
    assert result[1]["url"] == "https://doi.org/10.1/test"


def test_guideline_partial_failure_preserves_local_results(monkeypatch):
    monkeypatch.delenv("AMA_GUIDELINES_PATH", raising=False)
    monkeypatch.setattr(medical, "_get", lambda url: "invalid JSON")
    result = medical.guideline_search("CKD")
    assert "Europe PMC" in result["error"] and result["results"][0]["source"] == "local_index"


def test_generic_disease_word_does_not_match_an_unrelated_local_guideline(monkeypatch):
    monkeypatch.delenv("AMA_GUIDELINES_PATH", raising=False)
    assert medical.guideline_search("lung disease", live=False) == []
    assert medical.guideline_search("disease management", live=False) == []
    assert medical.guideline_search("chronic kidney disease", live=False)[0]["org"] == "KDIGO"


def test_guideline_retries_transient_failure_without_changing_the_query(monkeypatch):
    requests, sleeps = [], []

    def get(url):
        requests.append(url)
        if len(requests) == 1:
            raise medical.RetrievalError("Network request failed or timed out", retryable=True)
        return json.dumps({"resultList": {"result": [{"pmid": "123", "title": "Lung guideline"}]}})

    monkeypatch.setattr(medical, "_get", get)
    monkeypatch.setattr(medical.time, "sleep", sleeps.append)
    result = medical.guideline_search("lung disease", max_results=2)
    assert len(requests) == 2 and requests[0] == requests[1]
    assert sleeps == [0.5]
    assert len(result) == 1 and result[0]["source"] == "europepmc"
    assert result[0]["title"] == "Lung guideline"


@pytest.mark.parametrize("retryable,attempts", [(True, 2), (False, 1)])
def test_guideline_failure_is_bounded_and_reports_cause_with_local_results(monkeypatch, retryable, attempts):
    requests = []

    def get(url):
        requests.append(url)
        raise medical.RetrievalError("Remote server returned HTTP 503" if retryable
                                     else "Remote server returned HTTP 400", retryable=retryable)

    monkeypatch.delenv("AMA_GUIDELINES_PATH", raising=False)
    monkeypatch.setattr(medical, "_get", get)
    monkeypatch.setattr(medical.time, "sleep", lambda _: None)
    result = medical.guideline_search("CKD")
    assert len(requests) == attempts
    assert "HTTP 503" in result["error"] if retryable else "HTTP 400" in result["error"]
    assert result["results"][0]["source"] == "local_index"


def test_guideline_deduplication_preserves_local_metadata_and_order(monkeypatch):
    local = [{"title": "Curated", "url": "https://pubmed.ncbi.nlm.nih.gov/123/",
              "source": "local_index", "key_points": ["curated detail"]}]
    monkeypatch.setattr(medical, "_local_guidelines", lambda query: local)
    monkeypatch.setattr(medical, "_get", lambda url: json.dumps({"resultList": {"result": [
        {"pmid": "999", "title": "Other"}, {"pmid": "123", "title": "Duplicate"}]}}))
    result = medical.guideline_search("kidney")
    assert [row["title"] for row in result] == ["Curated", "Other"]
    assert result[0]["key_points"] == ["curated detail"]


def test_bad_local_index_does_not_block_live_search(monkeypatch, tmp_path):
    monkeypatch.setenv("AMA_GUIDELINES_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setattr(medical, "_get", lambda url: '{"resultList":{"result":[]}}')
    result = medical.guideline_search("kidney")
    assert "local guideline index" in result["error"] and result["results"] == []


def test_search_text_cleaning_removes_markup_and_noise():
    page = """<html><head><title>Guide &amp; care</title><style>hidden</style></head>
    <body><header>logo</header><nav>menu</nav><main><h1>Kidney care</h1>
    <p>Evidence &amp; <b>recommendations</b>.</p></main><script>bad()</script>
    <footer>copyright</footer></body></html>"""
    assert medical._clean(page) == "Kidney care Evidence & recommendations ."


def test_get_timeout_and_does_not_expose_request_secrets(monkeypatch):
    def fail(request, timeout):
        assert timeout == 20 and request.get_header("User-agent").startswith("ama/")
        raise URLError("https://example.org?api_key=SECRET")

    monkeypatch.setattr(medical, "urlopen", fail)
    with pytest.raises(ValueError, match="Network request failed") as error:
        medical._get("https://example.org?api_key=SECRET")
    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize("content_type,raw,message", [
    ("application/pdf", b"%PDF", "PDF extraction"),
    ("image/png", b"image", "Unsupported response"),
    ("text/html", b"123456", "download limit"),
])
def test_get_rejects_binary_or_oversized_responses(monkeypatch, content_type, raw, message):
    class Response:
        headers = Message()
        headers["Content-Type"] = content_type

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, size):
            return raw[:size]

    monkeypatch.setattr(medical, "urlopen", lambda *args, **kwargs: Response())
    monkeypatch.setattr(medical, "_MAX_BYTES", 5)
    with pytest.raises(ValueError, match=message):
        medical._get("https://example.org/guide")


@pytest.mark.parametrize("kwargs", [{"retmax": 0}, {"retmax": True}, {"retmax": 51}, {"abstract": "false"}])
def test_pubmed_validates_arguments(kwargs):
    with pytest.raises(ValueError):
        medical.pubmed_search("query", **kwargs)


@pytest.mark.parametrize('disabled',['guideline_search','paper_fulltext','clinical_trial_search','pubmed_search','analyze_images'])
def test_registered_tools_only_expose_eight_domain_experts(disabled):
    from ama.domain_expert_tools import EXPERT_TOOL_NAMES
    tools = load_tools("src/ama/medical_tools.py")
    assert tuple(tool.name for tool in tools) == EXPERT_TOOL_NAMES
    model = FakeModel(calls(call(disabled, '{}')), "done")
    agent = Agent(model, tools=tools)
    assert agent.chat("Find a guideline offline") == "done"
    assert len(model.requests[0][1]) == 8
    assert f"unknown tool: {disabled}" in json.loads(agent.history[2]["content"])["error"]


FULLTEXT = """<article><front><article-meta><title-group>
<article-title>A <italic>clinical</italic> study</article-title></title-group>
<abstract><p>Short abstract.</p></abstract></article-meta></front><body>
<p>Opening paragraph.</p><sec id="methods"><title>Materials and Methods</title>
<p>First <italic>inline</italic> paragraph.</p><sec id="cohort"><title>Participants</title>
<p>Second paragraph.</p></sec></sec><sec id="results"><title>Results</title>
<p>Observed outcomes.</p></sec></body><back><ref-list><ref>Not body text.</ref></ref-list></back></article>"""


def test_fulltext_sections_preserve_nested_text_and_paragraphs(monkeypatch):
    urls = []
    monkeypatch.setattr(medical, "_get", lambda url: urls.append(url) or FULLTEXT)
    result = medical.paper_fulltext("pmc7092803")
    assert urls == [medical.EPMC_REST + "/PMC7092803/fullTextXML"]
    assert result["title"] == "A clinical study" and result["pmcid"] == "PMC7092803"
    assert [s["id"] for s in result["sections"]] == ["abstract", "body", "methods", "results"]
    assert result["sections"][2]["text"] == (
        "Materials and Methods\nFirst inline paragraph.\nParticipants\nSecond paragraph.")
    assert "Not body text" not in json.dumps(result)
    assert result["truncated"] is False


def test_fulltext_heading_selection_and_total_character_budget(monkeypatch):
    monkeypatch.setattr(medical, "_get", lambda url: FULLTEXT)
    selected = medical.paper_fulltext("PMC7092803", section="METHODS", max_chars=25)
    assert len(selected["sections"]) == 1
    assert selected["sections"][0]["id"] == "methods" and selected["truncated"]
    assert selected["sections"][0]["truncated"] and len(selected["sections"][0]["text"]) == 25
    partial = medical.paper_fulltext("PMC7092803", section="materials", max_chars=1000)
    assert partial["sections"][0]["id"] == "methods"
    limited = medical.paper_fulltext("PMC7092803", max_chars=30)
    assert sum(len(s["text"]) for s in limited["sections"]) == 30 and limited["truncated"]
    missing = medical.paper_fulltext("PMC7092803", section="unknown")
    assert "error" in missing and missing["available_sections"]


def test_fulltext_unstructured_body_and_missing_section_ids(monkeypatch):
    monkeypatch.setattr(medical, "_get", lambda url: "<article><body><p>Unstructured text.</p></body></article>")
    assert medical.paper_fulltext("PMC123")["sections"] == [
        {"id": "body", "title": "Body", "text": "Unstructured text.", "truncated": False}]
    monkeypatch.setattr(medical, "_get", lambda url: '<article><body><sec sec-type="methods"><p>Text</p></sec></body></article>')
    assert medical.paper_fulltext("PMC123")["available_sections"] == [{"id": "section-1", "title": "methods"}]


@pytest.mark.parametrize("response", ["<broken", "<response><error>Not available</error></response>",
                                      "<article><body/></article>"])
def test_fulltext_unavailable_or_malformed_returns_error(monkeypatch, response):
    monkeypatch.setattr(medical, "_get", lambda url: response)
    result = medical.paper_fulltext("PMC123")
    assert "error" in result and result["pmcid"] == "PMC123"


@pytest.mark.parametrize("arguments", [
    {"pmcid": "123"}, {"pmcid": "PMC123/../../private"}, {"pmcid": None},
    {"pmcid": "PMC123", "max_chars": 0}, {"pmcid": "PMC123", "section": []},
])
def test_fulltext_bad_arguments_do_not_fetch(monkeypatch, arguments):
    monkeypatch.setattr(medical, "_get", lambda url: pytest.fail("invalid arguments made a request"))
    with pytest.raises(ValueError):
        medical.paper_fulltext(**arguments)


def test_trials_query_filters_and_structured_fields(monkeypatch):
    urls = []
    study = {"protocolSection": {
        "identificationModule": {"nctId": "NCT12345678", "briefTitle": "Clinical study"},
        "statusModule": {"overallStatus": "RECRUITING", "lastUpdatePostDateStruct": {"date": "2026-10-01"}},
        "designModule": {"phases": ["PHASE3"], "studyType": "INTERVENTIONAL"},
        "conditionsModule": {"conditions": ["Psoriasis"]},
        "armsInterventionsModule": {"interventions": [{"name": "Study drug", "type": "DRUG"}]},
        "descriptionModule": {"briefSummary": "s" * 1100},
        "eligibilityModule": {"eligibilityCriteria": "e" * 3100, "minimumAge": "18 Years", "sex": "ALL",
                              "healthyVolunteers": False},
        "contactsLocationsModule": {"locations": [{"facility": "Hospital", "city": "Boston", "country": "United States"}] * 6},
    }}
    monkeypatch.setattr(medical, "_get", lambda url: urls.append(url) or json.dumps({"studies": [study]}))
    result = medical.clinical_trial_search("psoriasis & arthritis", "drug A+B", "recruiting", max_results=2)
    params = parse_qs(urlsplit(urls[0]).query)
    assert params == {"query.cond": ["psoriasis & arthritis"], "query.intr": ["drug A+B"],
                      "filter.overallStatus": ["RECRUITING"], "pageSize": ["2"], "format": ["json"],
                      "filter.advanced": ["AREA[Condition](psoriasis & arthritis) AND (AREA[InterventionName](drug A+B) OR AREA[InterventionOtherName](drug A+B))"], "sort": ["@relevance"]}
    row = result[0]
    assert row["nct_id"] == "NCT12345678" and row["url"].endswith("/NCT12345678")
    assert row["phase"] == ["PHASE3"] and row["last_update"] == "2026-10-01"
    assert len(row["summary"]) == 1000 and len(row["eligibility"]["criteria"]) == 3000
    assert row["eligibility"]["healthy_volunteers"] is False and len(row["locations"]) == 5
    assert all(row["truncated"].values())
    assert row["search_context"]["individual_eligibility_assessed"] is False
    assert row["search_context"]["condition_scope"] == "registered_condition_field"


def test_trials_optional_fields_empty_results_and_errors(monkeypatch):
    monkeypatch.setattr(medical, "_get", lambda url: '{"studies":[]}')
    assert medical.clinical_trial_search("psoriasis") == []
    monkeypatch.setattr(medical, "_get", lambda url: json.dumps({"studies": [{
        "protocolSection": {"identificationModule": {"nctId": "NCT12345678"}}}]}))
    row = medical.clinical_trial_search("psoriasis")[0]
    assert row["locations"] == [] and row["phase"] == [] and row["summary"] == ""
    monkeypatch.setattr(medical, "_get", lambda url: '<html>Access denied</html>')
    assert "error" in medical.clinical_trial_search("psoriasis")
    monkeypatch.setattr(medical, "_get", lambda url: '{"other":[]}')
    assert "error" in medical.clinical_trial_search("psoriasis")


@pytest.mark.parametrize("function,arguments", [
    (medical.paper_fulltext, {"pmcid": "PMC123"}),
    (medical.clinical_trial_search, {"condition": "psoriasis"}),
])
def test_online_tools_return_network_errors(monkeypatch, function, arguments):
    def fail(url):
        raise ValueError("Remote server returned HTTP 404")
    monkeypatch.setattr(medical, "_get", fail)
    assert "error" in function(**arguments)


@pytest.mark.parametrize("arguments", [
    {"condition": ""}, {"condition": "psoriasis", "max_results": True},
    {"condition": "psoriasis", "status": "bogus"}, {"condition": "psoriasis", "intervention": []},
])
def test_trials_validates_arguments(monkeypatch, arguments):
    monkeypatch.setattr(medical, "_get", lambda url: pytest.fail("invalid arguments made a request"))
    with pytest.raises(ValueError):
        medical.clinical_trial_search(**arguments)
