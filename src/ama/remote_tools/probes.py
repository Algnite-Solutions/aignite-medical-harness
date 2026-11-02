"""Input-only, model-free positive tool coverage for the registered CDM adapter."""
from contextlib import contextmanager
import json
import time
from uuid import uuid4

from ..data import load_dataset
from ..regression.config import REGISTRY
from ..regression.inputs import canonical
from .protocol import RemoteError, parameter_validator


CDM_PROBES = {
    'physical_examination': {'arguments': {}, 'assertions': ['physical_header', 'physical_evidence']},
    'laboratory_results': {'arguments': {}, 'assertions': ['laboratory_object', 'result_evidence']},
    'microbiology': {'arguments': {}, 'assertions': ['microbiology_results_or_explicit_empty', 'microbiology_evidence']},
    'list_imaging': {'arguments': {}, 'assertions': ['catalog_metadata_without_findings']},
    'imaging': {'arguments': {'report_id': 'from_same_session_catalog'},
                'assertions': ['positive_report_matches_catalog', 'report_text_and_evidence',
                               'unknown_report_explicit_error_without_evidence']},
}
PROBE_POLICY_SHA256 = canonical({'schema': 'ama-cdm-tool-probe-v1', 'tools': CDM_PROBES,
                               'sessions': 'independent_from_benchmark_and_each_other',
                               'imaging': 'search_locked_cohort_for_positive_report_or_block'})


def coverage_summary(*, call_count=6, session_count=4):
    return {'schema': 'ama-tool-probe-coverage-v1', 'policy_sha256': PROBE_POLICY_SHA256,
            'status': 'passed', 'expected_tools': sorted(CDM_PROBES),
            'checked_tools': sorted(CDM_PROBES),
            'call_count': call_count, 'session_count': session_count,
            'assertions': {name: {assertion: True for assertion in probe['assertions']}
                           for name, probe in CDM_PROBES.items()}}


def validate_coverage(benchmark, summary):
    if (benchmark != 'mimic-cdm' or set(REGISTRY[benchmark].tool_names) != set(CDM_PROBES)
            or not isinstance(summary, dict)
            or type(summary.get('call_count')) is not int or summary['call_count'] < 6
            or type(summary.get('session_count')) is not int or summary['session_count'] < 4
            or summary != coverage_summary(call_count=summary['call_count'], session_count=summary['session_count'])):
        raise RemoteError('tool_probe_coverage_incomplete')


def _require(condition):
    if not condition:
        raise RemoteError('tool_probe_assertion_failed')


def probe_tools(benchmark, client, inputs, episode_ids, cache, *, max_seconds=60, trace_file=None):
    from ..recorder import write_json
    deadline = time.monotonic() + max_seconds
    original_request, original_config = client.request, client.config
    outcome = {'status': 'failed', 'category': 'tool_probe_assertion_failed'}

    def bounded_request(method, path, payload=None):
        remaining = deadline - time.monotonic()
        if remaining <= 0 and method != 'DELETE':
            raise RemoteError('tool_probe_budget_exhausted')
        allowance = max(.001, remaining / 2) if remaining > 0 else 1.0
        client.config = original_config.model_copy(update={
            'connect_timeout_seconds': min(original_config.connect_timeout_seconds, allowance),
            'request_timeout_seconds': min(original_config.request_timeout_seconds, allowance)})
        result = original_request(method, path, payload)
        if time.monotonic() >= deadline and method != 'DELETE':
            raise RemoteError('tool_probe_budget_exhausted')
        return result

    client.request = bounded_request
    try:
        summary = _probe_tools(benchmark, client, inputs, episode_ids, cache)
        outcome = {'status': 'passed', 'coverage': summary}
        return summary
    except (ValueError, TypeError, KeyError) as exc:
        outcome['category'] = exc.category if isinstance(exc, RemoteError) else 'tool_probe_assertion_failed'
        if isinstance(exc, RemoteError):
            raise
        raise RemoteError('tool_probe_assertion_failed') from None
    finally:
        client.request, client.config = original_request, original_config
        if trace_file is not None:
            write_json(trace_file, {**outcome, 'events': client.events})


def _probe_tools(benchmark, client, inputs, episode_ids, cache):
    if benchmark != 'mimic-cdm':
        raise RemoteError('tool_probe_unsupported')
    info = client.info()
    specs = {tool.name: tool for tool in info.tools}
    if set(specs) != set(CDM_PROBES) or set(REGISTRY[benchmark].tool_names) != set(CDM_PROBES):
        raise RemoteError('tool_probe_coverage_incomplete')
    dataset = load_dataset(inputs, with_targets=False)
    episodes = {ep.id: ep for ep in dataset.episodes}
    if not episode_ids or any(eid not in episodes or not episodes[eid].turns for eid in episode_ids):
        raise RemoteError('tool_probe_inputs_invalid')

    @contextmanager
    def session(eid):
        value = None
        try:
            with client.session(eid, cache) as value:
                value.release(episodes[eid].turns[0], inputs)
                yield value
        finally:
            if value is not None and value.cleanup_error:
                raise RemoteError('candidate_probe_cleanup_failed')

    def call(value, name, arguments=None, *, success=True):
        arguments = {} if arguments is None else arguments
        _require(not list(parameter_validator(specs[name].parameters).iter_errors(arguments)))
        result = value.call('probe-' + uuid4().hex, name, arguments)
        if success:
            _require(result.status == 'ok' and result.error is None and not result.images)
        else:
            _require(result.status == 'error' and bool(result.error) and not result.evidence_ids and not result.images)
        return result

    first = episode_ids[0]
    with session(first) as value:
        result = call(value, 'physical_examination')
        _require(result.text.startswith('Physical examination:\n')
                 and result.evidence_ids == ['physical-examination'])
    with session(first) as value:
        result = call(value, 'laboratory_results')
        payload = json.loads(result.text)
        _require(isinstance(payload, dict) and payload.get('evidence_id') == 'laboratory-tests'
                 and isinstance(payload.get('results'), list))
        ids = ['laboratory-tests']
        for row in payload['results']:
            _require(isinstance(row, dict) and isinstance(row.get('itemid'), str)
                     and row.get('evidence_id') == 'lab-' + row['itemid']
                     and {'label', 'fluid', 'category', 'value', 'ref_range_lower', 'ref_range_upper'} <= row.keys())
            ids.append(row['evidence_id'])
        _require(result.evidence_ids == list(dict.fromkeys(ids)))
    with session(first) as value:
        result = call(value, 'microbiology')
        _require(result.evidence_ids == ['microbiology'])
        if result.text != 'No microbiology results available for this admission.':
            payload = json.loads(result.text)
            _require(isinstance(payload, dict) and isinstance(payload.get('results'), list)
                     and all(isinstance(row, dict) for row in payload['results']))
    covered = {'physical_examination', 'laboratory_results', 'microbiology'}
    for eid in episode_ids:
        with session(eid) as value:
            result = call(value, 'list_imaging')
            payload = json.loads(result.text)
            _require(isinstance(payload, dict) and isinstance(payload.get('reports'), list)
                     and not result.evidence_ids)
            reports = payload['reports']
            _require(all(isinstance(row, dict) and set(row) == {'report_id', 'modality', 'region', 'exam_name'}
                         and all(isinstance(v, str) for v in row.values()) and row['report_id'] for row in reports))
            _require(len({row['report_id'] for row in reports}) == len(reports))
            covered.add('list_imaging')
            if not reports:
                continue
            report = reports[0]
            result = call(value, 'imaging', {'report_id': report['report_id']})
            payload = json.loads(result.text)
            _require(isinstance(payload, dict) and all(payload.get(k) == v for k, v in report.items())
                     and payload.get('evidence_id') == report['report_id']
                     and isinstance(payload.get('text'), str) and bool(payload['text'].strip())
                     and result.evidence_ids == [report['report_id']])
            call(value, 'imaging', {'report_id': 'probe-unknown-' + uuid4().hex}, success=False)
            covered.add('imaging')
            break
    if covered != set(CDM_PROBES):
        raise RemoteError('tool_probe_coverage_incomplete')
    summary = coverage_summary(call_count=sum(e['kind'] == 'remote_call' for e in client.events),
                               session_count=sum(e['kind'] == 'remote_session' for e in client.events))
    validate_coverage(benchmark, summary)
    return summary
