"""Failure attribution must not depend on provider null-vs-empty representation."""
import copy
from types import SimpleNamespace
import json

import pytest

from ama.regression.execution import assess_run, classify_scored_run


def fixture_run(tmp_path, cases):
    rows, calls = [], []
    expected = {}
    for i, case in enumerate(cases):
        eid = str(i)
        expected[eid] = ['t1']
        events = case.get('calls', [])
        rows.append({'episode_id': eid, 'turn_id': 't1', 'decision': case.get('decision'),
            'termination': case.get('termination', 'invalid_decision'), 'error': case.get('error'),
            'model_calls': len(events), 'output_validation': {}})
        calls.extend({'kind': 'model_call', 'episode_id': eid, 'turn_id': 't1', **e} for e in events)
    manifest = {'episode_ids': list(expected), 'expected_turns': expected, 'max_calls': 8,
                'termination': 'completed_with_errors', 'output_contract_version': 3}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    for filename, values in [('decisions.jsonl', rows), ('diagnostics.jsonl', calls)]:
        (tmp_path/filename).write_text(''.join(json.dumps(v)+'\n' for v in values))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    result = assess_run(tmp_path, SimpleNamespace(episode_ids=list(expected), expected_turns=expected))
    result.update(benchmark='rocov2', inference_exit_code=1, scoring_exit_code=0)
    checks = copy.deepcopy((result['checks'], result['output_checks']))
    classify_scored_run(result, {})
    # Classifier adds evaluator-derived checks but never loosens original checks.
    assert all(result['checks'][k] == v for k, v in checks[0].items())
    assert all(result['output_checks'][k] == v for k, v in checks[1].items())
    assert all(p.read_bytes() == content for p, content in before.items())
    return result


def response(finish='length', *, text=False, tools=0):
    return {'response_metadata': {'finish_reason': finish, 'text_content_present': text,
                                 'tool_call_count': tools}}


@pytest.mark.parametrize('termination,error', [
    ('api_error', 'ModelError: final reply must contain text'),
    ('invalid_decision', 'no JSON answer object in model reply'),
])
def test_null_and_empty_final_have_same_diagnosis(tmp_path, termination, error):
    result = fixture_run(tmp_path, [{'termination': termination, 'error': error, 'calls': [response()]}])
    assert result['category'] == 'accepted'
    assert result['deployment_eligible'] is False
    assert result['status'] == 'passed'
    assert result['output_diagnostics']['empty_final_text_turns'] == 1
    assert result['output_diagnostics']['missing_decision_length_turns'] == 1
    assert result['output_diagnostics']['transport_error_calls'] == 0


def test_earlier_length_and_other_stage_do_not_explain_invalid_output(tmp_path):
    result = fixture_run(tmp_path, [
        {'calls': [response(tools=1), response('stop', text=True)]},
        {'calls': [response()], 'decision': {'answer': 'synthetic'}, 'termination': 'completed'},
    ])
    d = result['output_diagnostics']
    assert d['length_finish_calls'] == 2
    assert d['missing_decision_length_turns'] == 0
    assert d['missing_decision_stop_turns'] == 1
    assert d['empty_final_text_turns'] == 0
    assert result['category'] == 'accepted'


def test_mixed_output_causes_are_explicit(tmp_path):
    result = fixture_run(tmp_path, [{'calls': [response()]}, {'calls': [response('stop', text=True)]}])
    assert result['category'] == 'accepted'
    assert result['output_diagnostics']['missing_decision_length_turns'] == 1
    assert result['output_diagnostics']['missing_decision_stop_turns'] == 1


@pytest.mark.parametrize('old_metadata', [{}, {'response_metadata': {'text_content_present': False}}])
def test_legacy_missing_finish_is_unknown(tmp_path, old_metadata):
    result = fixture_run(tmp_path, [{'calls': [old_metadata]}])
    assert result['category'] == 'model_output_unknown'
    assert result['status'] == 'failed'
    assert result['output_diagnostics']['missing_decision_unknown_finish_turns'] == 1
    assert result['output_diagnostics']['missing_decision_length_turns'] == 0


def test_transport_failure_not_hidden_by_another_length(tmp_path):
    result = fixture_run(tmp_path, [
        {'calls': [response()]},
        {'calls': [{'error': 'ModelError: connection failed'}], 'termination': 'api_error'},
    ])
    assert result['category'] == 'environment_failure'
    assert result['output_diagnostics']['transport_error_calls'] == 1


def test_not_executed_and_missing_call_records_are_not_inferred(tmp_path):
    result = fixture_run(tmp_path, [
        {'termination': 'not_executed'}, {'termination': 'api_error'},
        {'calls': [response(tools=1)], 'termination': 'call_limit'},
    ])
    d = result['output_diagnostics']
    assert d['empty_final_text_turns'] == 0
    assert d['missing_decision_length_turns'] == 0
    assert d['missing_decision_unknown_finish_turns'] == 0
    assert result['category'] == 'environment_failure'


def test_legacy_null_final_without_finish_is_explicitly_unknown(tmp_path):
    result = fixture_run(tmp_path, [{'calls': [{}], 'termination': 'api_error',
        'error': 'ModelError: final reply must contain text'}])
    assert result['category'] == 'model_output_unknown'
    assert result['output_diagnostics']['empty_final_text_turns'] == 1
    assert result['output_diagnostics']['missing_decision_unknown_finish_turns'] == 1
