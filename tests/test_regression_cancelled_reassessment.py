"""Explicit cancellation stays red even when legacy rows look complete."""
import json

import pytest

from ama.cli import _eval_run
from ama.concurrent_run import execute_concurrent
from ama.regression.execution import classify_scored_run, reassess_report
from ama.regression.inputs import canonical
from fakes import FakeModel
from test_regression import bundle


@pytest.mark.parametrize('stopping,passed', [
    ('cancelled', False), ('cancelled_or_budget', False),
    ('run_budget_exhausted', False), (None, True),
])
def test_explicit_stop_overrides_otherwise_passing_checks(stopping, passed):
    row = {'benchmark': 'mimic-cdm', 'inference_exit_code': 0, 'scoring_exit_code': 0,
        'checks': {'cohort_complete': True, 'all_turns_processed': True,
                   'tools_and_cleanup_ok': True, 'execution_completed': True},
        'output_checks': {'all_decisions_present': True, 'citations_valid': True,
                          'summaries_present': True}, 'stopping_category': stopping}
    classify_scored_run(row, {})
    assert (row['status'] == 'passed') is passed
    assert row['checks']['no_explicit_stop'] is passed
    if not passed:
        assert row['category'] == stopping
        assert row['clinical_scores_valid_for_comparison'] is False


@pytest.mark.parametrize('cancelled_at', ['suite', 'task', 'legacy_manifest'])
def test_reassessment_never_greens_cancelled_history(bundle, tmp_path, monkeypatch, cancelled_at):
    source, _, site = bundle
    original = tmp_path / 'original'
    runs = original / 'private' / 'rocov2' / 'runs'
    reply = json.dumps({'answer': {'caption': 'Synthetic prediction.'},
        'citations': ['image'], 'reasoning_summary': 'Synthetic explanation.'})
    run = execute_concurrent(source, FakeModel(), concurrency=1, runs_root=runs,
                             model_factory=lambda: FakeModel(reply))
    assert _eval_run(run) == 0
    manifest_file = run / 'manifest.json'
    manifest = json.loads(manifest_file.read_text())
    if cancelled_at == 'legacy_manifest':
        assert manifest['termination'] == 'completed'
        manifest['stopping_category'] = 'cancelled'
        manifest_file.write_text(json.dumps(manifest))
    scope = site['benchmarks']['rocov2']['sample']
    identity = {'input_lock_sha256': scope['inputs']['lock_sha256'],
                'scoring_lock_sha256': scope['evaluation']['lock_sha256'],
                'model_config_sha256': canonical(manifest['model_config'])}
    report = {'schema': 'ama-regression-acceptance-v1', 'suite': 'sample',
        'model': manifest['model'], 'status': 'cancelled' if cancelled_at == 'suite' else 'incomplete',
        'benchmarks': [{'benchmark': 'rocov2',
            'status': 'cancelled' if cancelled_at == 'task' else 'passed',
            'category': 'cancelled' if cancelled_at == 'task' else 'accepted',
            'inference_exit_code': 0, 'scoring_exit_code': 0,
            'identity': identity, 'fingerprint': canonical(identity)}]}
    original_report = original / 'report.json'
    original_report.write_text(json.dumps(report))
    site_file = tmp_path / 'site.json'
    site_file.write_text(json.dumps(site))
    before = {p: p.read_bytes() for p in original.rglob('*') if p.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail('reassessment must not call a model or container')

    monkeypatch.setattr('ama.model.Model.complete', forbidden)
    monkeypatch.setattr('ama.regression.execution.run_container', forbidden)
    result = reassess_report(site_file, original_report, tmp_path / 'assessment')
    assert result['acceptance'] == 'not_passed'
    assert result['status'] == ('cancelled' if cancelled_at == 'suite' else 'incomplete')
    if cancelled_at != 'suite':
        assert result['benchmarks'][0]['status'] == 'failed'
        assert result['benchmarks'][0]['category'] == 'cancelled'
    assert result['assessment']['model_calls_added'] == 0
    assert all(p.read_bytes() == value for p, value in before.items())
