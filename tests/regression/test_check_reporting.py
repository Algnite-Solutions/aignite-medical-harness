import copy
import json
from pathlib import Path

import pytest

from ama.regression import ci, reporting as r


def report(run='20', head='a'):
    identity = {k: 1 for k in r.COMPARISON_KEYS}
    identity['recovery_policy'] = None
    identity.update(suite='sample', benchmark='mimic-cxr', scorer='mimic_cxr_report',
                    model_config_sha256='a'*64, input_lock_sha256='b'*64,
                    scoring_lock_sha256='c'*64, scorer_implementation_sha256='d'*64,
                    inference_sha256='e'*64, output_contract_version=3,
                    regression_config_version='ama-regression-site-v1')
    return {'reporting_policy': r.POLICY, 'status': 'passed', 'category': 'accepted',
        'ci': {'run_id': run, 'run_attempt': '1', 'head_sha': head*40, 'repository': 'org/repo', 'event': 'pull_request'},
        'benchmarks': [{'benchmark': 'mimic-cxr', 'status': 'passed', 'identity': identity,
            'clinical_scores': {'case_mean_score': .25}, 'performance': {'mean_input_tokens': 100}}]}


def save(root, value):
    d = root/(value['ci']['run_id']+'-1'); (d/'public').mkdir(parents=True)
    (d/'finished.json').write_text(json.dumps({'finished_at': int(value['ci']['run_id'])}))
    (d/'public/report.json').write_text(json.dumps(value))


def test_first_check_excludes_old_manual_reports(tmp_path):
    old = report('19'); old.pop('reporting_policy'); save(tmp_path, old)
    current = report(); r.attach_previous(current, tmp_path)
    assert current['benchmarks'][0]['comparison'] == {'comparable': False, 'reason': 'first_check_no_previous_baseline'}


def test_previous_comparable_includes_failed_low_score_cross_commit(tmp_path):
    old = report('18', 'b'); old['status'] = 'incomplete'; old['benchmarks'][0]['status'] = 'failed'; save(tmp_path, old)
    recent = report('19'); recent['benchmarks'][0]['identity']['suite'] = 'full'; save(tmp_path, recent)
    current = report(); current['benchmarks'][0]['clinical_scores']['case_mean_score'] = .1
    current['benchmarks'][0]['performance']['mean_input_tokens'] = 80
    r.attach_previous(current, tmp_path)
    assert current['benchmarks'][0]['comparison']['run_id'] == '18'
    summary = r.summary(current)
    assert '(-0.1500)' in summary and '(-20.0000)' in summary and 'bbbbbbbb' in summary


def test_identity_changes_are_explicit(tmp_path):
    old = report('19'); old['benchmarks'][0]['identity']['scorer_implementation_sha256'] = 'f'*64; save(tmp_path, old)
    current = report(); r.attach_previous(current, tmp_path)
    assert current['benchmarks'][0]['comparison']['reason'] == 'different_scorer_implementation_sha256'


@pytest.mark.parametrize('scorer_files', [
    ('pathvqa_score.py', 'medframeqa_score.py'),
    ('pathvqa_score.py', 'cxr_report_v2.py'),
    ('task_metrics.py',),
    ('evaluation/__init__.py', 'evaluation/base.py', 'evaluation/open_qa.py'),
], ids=['legacy-ama-eval', 'legacy-main', 'legacy-task-metrics', 'evaluation-pkg'])
def test_scorer_identity_accepts_other_checkout_layouts(tmp_path, scorer_files):
    root = tmp_path / 'ama'
    (root / 'importers').mkdir(parents=True)
    files = ('scorer.py', 'cli.py', 'data.py', 'cxr_report.py', 'decisions.py',
             'importers/pathvqa.py', *scorer_files)
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name)
    before = r.scorer_identity(tmp_path)
    assert before == r.canonical({name: r.digest(root / name) for name in files})

    for name in scorer_files:
        (root / name).write_text('changed')
        assert r.scorer_identity(tmp_path) != before
        (root / name).write_text(name)

    (root / 'scorer.py').unlink()
    with pytest.raises(FileNotFoundError, match='scorer.py'):
        r.scorer_identity(tmp_path)


def test_usage_unknown_is_not_zero_and_rates_have_correct_denominators():
    calls = [{'usage': {'prompt_tokens': 100, 'completion_tokens': 10}, 'response_metadata': {'finish_reason': 'length'}},
             {'response_metadata': {'finish_reason': 'stop'}},
             {'error': 'transport', 'usage': {'prompt_tokens': 1000}}]
    result = r.request_metrics(calls, [{'output_validation': {'strict_compliance': True}}], 4)
    p = result['performance']
    assert p['mean_input_tokens'] == 100 and p['input_usage_requests'] == 1 and p['successful_requests'] == 2
    assert p['truncation_rate'] is None and p['strict_format_rate'] == .25
    assert p['length_requests'] == 1 and p['requests'] == 3
    assert r.request_metrics([{}], [], 1)['performance']['mean_input_tokens'] is None


def test_report_missing_top_category_uses_real_failure():
    raw = {'status': 'incomplete', 'benchmarks': [{'benchmark': 'mimic-cxr', 'status': 'failed', 'category': 'environment_failure'}]}
    result = ci.public_report(raw, {'selected_benchmarks': ['mimic-cxr']})
    assert result['category'] == 'environment_failure'


def test_token_missing_stays_sanitized_and_unexecuted_metrics_remain_unknown(tmp_path):
    raw = {'status': 'incomplete', 'category': 'ci_precondition_failed', 'benchmarks': [
        {'benchmark': 'mimic-cdm', 'status': 'blocked', 'category': 'token_missing',
         'model_calls': 0, 'error': 'secret-value /private/token', 'token_env': 'PRIVATE_ENV'},
        {'benchmark': 'mimic-cxr', 'status': 'passed', 'category': 'accepted',
         'observed_turns': 100, 'expected_turns': 100, 'clinical_scores': {'case_mean_score': .2910}}]}
    public = ci.public_report(raw, {'selected_benchmarks': ['mimic-cdm', 'mimic-cxr']})
    assert public['benchmarks'][0]['category'] == 'token_missing'
    assert public['benchmarks'][0]['model_calls'] == 0
    assert public['benchmarks'][0]['performance'] == {}
    ci.publish_public(tmp_path/'public', public)
    text = (tmp_path/'public/summary.md').read_text()
    assert 'blocked ?/? (token_missing)' in text
    assert 'parsed ?/?' in text and 'unknown [?/? stages]' in text
    assert 'parsed 0/' not in text and '0.0000' not in text
    assert 'passed 100/100' in text and '0.2910' in text
    assert 'token_missing' in (tmp_path/'public/junit.xml').read_text()
    for path in (tmp_path/'public').iterdir():
        assert not any(secret in path.read_text() for secret in ('secret-value', '/private/token', 'PRIVATE_ENV'))
    # Without a coordinator category, the fixed benchmark reason also reaches the top.
    raw.pop('category')
    assert ci.public_report(raw, public['ci'])['category'] == 'token_missing'


def test_malformed_history_cannot_fail_evaluation(tmp_path):
    d = tmp_path/'19-1'; (d/'public').mkdir(parents=True); (d/'finished.json').write_text('{}')
    for malformed in ('{', '[]', '{"ci":null}', json.dumps({**report('19'), 'benchmarks': [None]})):
        (d/'public/report.json').write_text(malformed)
        current = report(); r.attach_previous(current, tmp_path)
        assert current['status'] == 'passed'
        assert not current['benchmarks'][0]['comparison']['comparable']


def test_table_remains_contiguous_and_public_allows_only_medical_metrics():
    current = report(); current['benchmarks'].append(copy.deepcopy(current['benchmarks'][0]))
    text = r.summary(current)
    table_lines = [i for i, line in enumerate(text.splitlines()) if line.startswith('|')]
    assert table_lines == list(range(table_lines[0], table_lines[-1]+1))
    current['benchmarks'][0]['clinical_scores']['complete_submission_score'] = 1
    public = ci.public_report(current, {'selected_benchmarks': ['mimic-cxr']})
    assert 'complete_submission_score' not in public['benchmarks'][0]['clinical_scores']


def test_default_scope_disables_pathvqa_and_keeps_manual_support():
    root = Path(__file__).resolve().parents[2]
    for name in ('regression.nas.example.json', 'regression.example.json'):
        site = json.loads((root/'benchmarks'/name).read_text())
        assert not site['benchmarks']['pathvqa']['enabled']
        assert site['benchmarks']['mimic-cdm']['enabled'] and site['benchmarks']['mimic-cxr']['enabled']
    assert 'options: [all, mimic-cdm, mimic-cxr]' in (root/'.github/workflows/regression.yml').read_text()


def test_new_verified_manual_check_becomes_first_baseline(tmp_path):
    seed = report('9999999', 'b')
    check = {'id': 999999999, 'status': 'completed', 'head_sha': 'b'*40,
             'url': 'https://api.github.com/repos/org/repo/check-runs/999999999'}
    path = r.store_manual_baseline(seed, tmp_path, check, completed_at=10)
    assert path.name == 'manual-check-999999999'
    current = report('20'); r.attach_previous(current, tmp_path)
    assert current['benchmarks'][0]['comparison']['check_id'] == '999999999'
    assert '/runs/999999999' in r.summary(current)
    stored = json.loads((path/'public/report.json').read_text())
    assert stored['deployment_eligible'] is False
    # Numeric Check IDs are unrelated to Actions run IDs; completion time wins.
    newer = report('19'); save(tmp_path, newer)
    r.attach_previous(current, tmp_path)
    assert current['benchmarks'][0]['comparison']['run_id'] == '19'


def test_manual_seed_rejects_unverified_identity(tmp_path):
    import pytest
    with pytest.raises(ValueError, match='unverified'):
        r.store_manual_baseline(report(), tmp_path, {'id': 1, 'status': 'completed', 'head_sha': 'b'*40})


def test_historical_site_v2_is_retained_without_comparable_claim(tmp_path):
    old = report('19')
    old['benchmarks'][0]['identity']['regression_config_version'] = 'ama-regression-site-v2'
    save(tmp_path, old)
    path = tmp_path / '19-1/public/report.json'
    original = path.read_bytes()
    current = report()
    r.attach_previous(current, tmp_path)
    comparison = current['benchmarks'][0]['comparison']
    assert comparison['comparable'] is False
    assert comparison['reason'] == 'different_regression_config_version'
    assert path.read_bytes() == original
