"""Positive registered-tool coverage, input isolation and bounded failure traces."""
import json
from pathlib import Path

import pytest

from ama.importers.mimic_cdm import make_case_tools
from ama.remote_tools.client import ClientConfig
from ama.remote_tools.data import Registration, RegisteredData, _write_store
from ama.remote_tools.probes import CDM_PROBES, coverage_summary, probe_tools, validate_coverage
from ama.remote_tools.protocol import CallResponse, RemoteError, schema_digest, tool_specs
from ama.remote_tools.service import ToolService
from ama.regression.inputs import digest
from tests.support.remote_tools import DirectClient


@pytest.fixture
def cdm_probe(tmp_path, monkeypatch):
    inputs = tmp_path / 'inputs'; inputs.mkdir()
    cases = {eid: {'hadm_id': eid, 'hpi': 'synthetic presentation', 'pe': 'synthetic exam',
                   'labs': [], 'microbiology': [], 'imaging': []} for eid in ('case-A', 'case-B')}
    cases['case-B']['imaging'] = [{'modality': 'CT', 'region': 'abdomen', 'exam_name': 'synthetic scan',
                                  'text': 'Synthetic imaging findings.'}]
    episodes = [{'id': eid, 'turns': [{'id': 't1', 'evidence': [{'id': 'hpi', 'text': case['hpi']}]}]}
                for eid, case in cases.items()]
    (inputs / 'dataset.json').write_text(json.dumps({'schema': 'ama-dataset', 'name': 'probe-fixture',
                                                    'splits': {'all': list(cases)}}))
    (inputs / 'episodes.jsonl').write_text(''.join(json.dumps(ep) + '\n' for ep in episodes))
    (inputs / 'instructions.txt').write_text('Synthetic probe inputs.')
    (inputs / 'targets.jsonl').write_text('PRIVATE MUST NOT READ')
    (inputs / 'eval.json').write_text('PRIVATE MUST NOT READ')
    registered = tmp_path / 'registered'; registered.mkdir()
    _write_store(registered, cases, [], [(eid, 0, 't1', '[{"id":"hpi"}]') for eid in cases])
    specs = tool_specs(make_case_tools({'cases': cases, 'mapping': []}, 'case-A'))
    registration = Registration.model_validate({'schema': 'ama-tools-registration-v1',
        'adapter': 'mimic-cdm', 'adapter_version': 'mimic-cdm-read-v1', 'data_version': 'probe-fixture-v1',
        'source_lock_sha256': '1'*64, 'input_lock_sha256': '2'*64, 'tool_lock_sha256': '3'*64,
        'source_files': {}, 'database_sha256': digest(registered / 'data.sqlite3'),
        'tool_schema_sha256': schema_digest(specs), 'episodes': 2, 'turns': 2})
    (registered / 'registration.json').write_text(json.dumps(registration.model_dump(by_alias=True)))
    data = RegisteredData(registered, digest(registered / 'registration.json'))
    monkeypatch.setenv('PROBE_TOKEN', 'synthetic-token')
    service = ToolService(data, code_version='test', environment_id='candidate-test', token_env='PROBE_TOKEN',
                          work_directory=tmp_path / 'work')
    config = ClientConfig.model_validate({'schema': 'ama-tools-client-v1', 'base_url': 'http://unused.invalid',
        'token_env': 'PROBE_TOKEN', 'code_version': 'test', 'environment_id': 'candidate-test',
        'data': data.identity().model_dump(), 'tool_schema_sha256': schema_digest(specs)})
    client = DirectClient(config, service)
    yield inputs, service, client
    service.close()


def run_probe(cdm_probe, tmp_path, **kwargs):
    inputs, _, client = cdm_probe
    return probe_tools('mimic-cdm', client, inputs, ['case-A', 'case-B'], tmp_path / 'cache',
                       trace_file=tmp_path / 'probe.json', **kwargs)


def test_all_registered_tools_called_with_positive_and_negative_assertions(cdm_probe, tmp_path, monkeypatch):
    inputs, service, client = cdm_probe
    original = Path.open
    def guard(path, *args, **kwargs):
        assert path.name not in {'targets.jsonl', 'eval.json'}
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guard)
    summary = run_probe(cdm_probe, tmp_path)
    validate_coverage('mimic-cdm', summary)
    calls = [payload for method, path, payload in client.requests if path.endswith('/calls')]
    assert {item['tool'] for item in calls} == set(CDM_PROBES)
    assert len(calls) == 7  # first case has no imaging; the second provides positive coverage
    assert summary['call_count'] == 7 and summary['session_count'] == 5
    assert [item['arguments'] for item in calls if item['tool'] == 'imaging'][0] == {'report_id': 'imaging-1'}
    sessions = [e for e in client.events if e['kind'] == 'remote_session']
    assert len({e['session_id'] for e in sessions}) == 5
    assert not service.sessions and not list(service.work_directory.iterdir())
    assert json.loads((tmp_path / 'probe.json').read_text())['status'] == 'passed'


@pytest.mark.parametrize('tool', sorted(CDM_PROBES))
def test_failure_of_any_registered_tool_blocks_and_keeps_trace(cdm_probe, tmp_path, monkeypatch, tool):
    _, service, client = cdm_probe
    original = service._call
    def broken(sid, value, request):
        if request.tool == tool:
            return CallResponse(session_id=sid, call_id=request.call_id, tool=tool,
                                status='error', text='unavailable', error='backend_failed')
        return original(sid, value, request)
    monkeypatch.setattr(service, '_call', broken)
    with pytest.raises(RemoteError, match='tool_probe_assertion_failed'):
        run_probe(cdm_probe, tmp_path)
    trace = json.loads((tmp_path / 'probe.json').read_text())
    assert trace['status'] == 'failed'
    assert any(e.get('tool') == tool and e['status'] == 'error' for e in trace['events'])
    assert not service.sessions


def test_no_imaging_anywhere_is_incomplete_instead_of_silently_removing_tool(cdm_probe, tmp_path, monkeypatch):
    _, service, _ = cdm_probe
    original = service.data.case
    monkeypatch.setattr(service.data, 'case', lambda eid: {**original(eid), 'imaging': []})
    with pytest.raises(RemoteError, match='tool_probe_coverage_incomplete'):
        run_probe(cdm_probe, tmp_path)
    assert not service.sessions


def test_http_ok_with_bad_tool_content_and_false_negative_are_not_coverage(cdm_probe, tmp_path, monkeypatch):
    _, service, _ = cdm_probe
    original = service._call
    def false_success(sid, value, request):
        if request.tool == 'imaging' and request.arguments['report_id'].startswith('probe-unknown-'):
            return CallResponse(session_id=sid, call_id=request.call_id, tool=request.tool, status='ok', text='ok')
        return original(sid, value, request)
    monkeypatch.setattr(service, '_call', false_success)
    with pytest.raises(RemoteError, match='tool_probe_assertion_failed'):
        run_probe(cdm_probe, tmp_path)


def test_probe_deadline_limits_each_request_and_persists_failure(cdm_probe, tmp_path, monkeypatch):
    import ama.remote_tools.probes as probes
    _, service, client = cdm_probe
    clock = [0.0]
    monkeypatch.setattr(probes.time, 'monotonic', lambda: clock[0])
    original = client.request
    def slow(method, path, payload=None):
        assert client.config.connect_timeout_seconds <= .5
        assert client.config.request_timeout_seconds <= .5
        result = original(method, path, payload)
        clock[0] += 2
        return result
    monkeypatch.setattr(client, 'request', slow)
    with pytest.raises(RemoteError, match='tool_probe_budget_exhausted'):
        run_probe(cdm_probe, tmp_path, max_seconds=1)
    trace = json.loads((tmp_path / 'probe.json').read_text())
    assert trace['category'] == 'tool_probe_budget_exhausted' and not service.sessions


def test_missing_tool_and_unsupported_adapter_fail_closed(cdm_probe, tmp_path, monkeypatch):
    inputs, _, client = cdm_probe
    info = client.info()
    monkeypatch.setattr(client, 'info', lambda: info.model_copy(update={'tools': info.tools[:-1]}))
    with pytest.raises(RemoteError, match='tool_probe_coverage_incomplete'):
        run_probe(cdm_probe, tmp_path)
    with pytest.raises(RemoteError, match='tool_probe_unsupported'):
        probe_tools('medagentbench', client, inputs, ['case-A'], tmp_path / 'other')
