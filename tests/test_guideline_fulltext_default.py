"""Full-text delivery regressions; all remote responses are mocked."""
import json
import pytest
from ama import medical_tools as medical


def setup_search(monkeypatch, tmp_path, xml):
    index = tmp_path / 'index.json'
    index.write_text('[]')
    monkeypatch.setenv('AMA_GUIDELINES_PATH', str(index))
    urls = []
    article = {'pmid': '123', 'pmcid': 'PMC123', 'title': 'Acute cholecystitis guideline',
               'pubYear': '2024', 'pubTypeList': {'pubType': ['Practice Guideline']},
               'abstractText': 'Diagnostic criteria. ' + 'x' * 1000}
    def get(url):
        urls.append(url)
        return xml if url.endswith('/fullTextXML') else json.dumps({'resultList': {'result': [article]}})
    monkeypatch.setattr(medical, '_get', get)
    return urls


def test_default_delivers_late_diagnostic_table_without_cutoff(monkeypatch, tmp_path):
    xml = '<article><body><sec id="intro"><p>' + 'x' * 60000 + '</p></sec>' + (
        '<sec id="criteria"><title>Diagnosis</title><table-wrap><table><tr><td>A+B+C</td>'
        '<td>Definite diagnosis</td></tr></table></table-wrap></sec></body></article>')
    urls = setup_search(monkeypatch, tmp_path, xml)
    row = medical.guideline_search('cholecystitis')[0]
    assert len(urls) == 2
    assert len(row['abstract']) > 800 and not row['abstract_truncated']
    assert row['fulltext_status'] == 'available'
    result = row['fulltext']
    assert not result['truncated']
    assert sum(len(s['text']) for s in result['sections']) > 60000
    assert 'A+B+C\nDefinite diagnosis' in result['sections'][-1]['text']
    assert result['sections'][-1]['source_url'].endswith('#criteria')


def test_failed_body_keeps_metadata_and_reports_unavailable(monkeypatch, tmp_path):
    setup_search(monkeypatch, tmp_path, '<error>Access restricted</error>')
    row = medical.guideline_search('cholecystitis')[0]
    assert row['pmid'] == '123' and len(row['abstract']) > 800
    assert row['fulltext_status'] == 'unavailable' and row['fulltext']['error']


def test_metadata_only_and_offline_never_fetch_body(monkeypatch, tmp_path):
    urls = setup_search(monkeypatch, tmp_path, '')
    assert 'fulltext' not in medical.guideline_search('cholecystitis', include_fulltext=False)[0]
    assert len(urls) == 1
    urls.clear()
    assert medical.guideline_search('cholecystitis', live=False) == []
    assert urls == []


def test_fulltext_default_and_image_only_table_are_explicit(monkeypatch):
    xml = '<article><body><p>' + 'x' * 60000 + '</p><table-wrap id="T1"><caption>Criteria</caption><graphic href="t1.jpg"/></table-wrap></body></article>'
    monkeypatch.setattr(medical, '_get', lambda url: xml)
    result = medical.paper_fulltext('PMC123')
    assert len(result['sections'][0]['text']) > 60000 and not result['truncated']
    assert result['image_only_tables'][0]['id'] == 'T1'
    capped = medical.paper_fulltext('PMC123', max_chars=100)
    assert capped['truncated'] and len(capped['sections'][0]['text']) == 100


def test_include_fulltext_validated_before_network(monkeypatch):
    monkeypatch.setattr(medical, '_get', lambda url: pytest.fail('unexpected network'))
    with pytest.raises(ValueError, match='include_fulltext'):
        medical.guideline_search('cholecystitis', include_fulltext='true')
