"""Synthetic acceptance, GitHub provenance, drain and rollback boundaries."""
from copy import deepcopy
from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import zipfile

import pytest

from ama import deployment as d
from ama import promotion as p
from ama.regression.config import REGISTRY
from ama.regression.inputs import canonical
from ama.remote_tools.protocol import RemoteError
from ama.remote_tools.probes import PROBE_POLICY_SHA256, coverage_summary
from test_deployment import candidate, fake_docker


def encoded(value):
    return json.dumps(value).encode()


@pytest.fixture
def accepted(candidate, tmp_path, monkeypatch):
    config, candidate_state = candidate
    monkeypatch.setenv(config.token_env, 'synthetic')
    monkeypatch.setenv('TEST_SHARED_TOKEN', 'synthetic')
    monkeypatch.setenv('TEST_GITHUB_TOKEN', 'synthetic')
    monkeypatch.setattr(d, '_run', fake_docker(config))
    monkeypatch.setattr(d, '_ready', lambda *a, **k: None)
    manifest = d.deploy(config, candidate_state)
    # Fixture has two synthetic cases; production registration still mandates 100.
    monkeypatch.setitem(REGISTRY, 'mimic-cdm', replace(REGISTRY['mimic-cdm'], sample_count=2))
    site = tmp_path / 'site.json'
    site.write_bytes(encoded({'schema': 'ama-regression-site-v2', 'benchmarks': {
        'mimic-cdm': {'enabled': True, 'view': 'interactive'}, 'pathvqa': {'enabled': False}}}))
    shared = p.SharedConfig.model_validate({'schema': 'ama-tools-shared-v1', 'name': 'shared-dev',
        'host_port': 18100, 'token_env': 'TEST_SHARED_TOKEN', 'site_config_file': str(site),
        'github_repository': 'owner/repo', 'github_token_env': 'TEST_GITHUB_TOKEN',
        'drain_timeout_seconds': .01})
    identity = {'suite': 'sample', 'benchmark': 'mimic-cdm', 'source_sha256': 'b'*64,
        'candidate_manifest_sha256': d.candidate_identity_sha256(manifest), 'tools_release_sha256': config.release_sha256,
        'input_lock_sha256': manifest['data']['input_lock_sha256'], 'recovery_policy': None}
    identity['tool_probe_policy_sha256'] = PROBE_POLICY_SHA256
    checks = dict.fromkeys(['cohort_complete', 'execution_completed', 'all_turns_processed',
        'tools_and_cleanup_ok', 'model_transport_ok', 'model_call_accounting', 'calls_within_limit',
        'scoring_completed', 'inference_exit_valid', 'no_explicit_stop'], True)
    report = {'schema': 'ama-ci-report-v1', 'suite': 'sample', 'status': 'passed', 'acceptance': 'passed',
        'harness': {'source_git_sha': 'f'*40, 'source_sha256': 'b'*64},
        'benchmarks': [{'benchmark': 'mimic-cdm', 'status': 'passed', 'category': 'accepted',
            'checks': checks, 'contract_checks': dict.fromkeys(['all_decisions_present', 'citations_valid', 'summaries_present'], True),
            'inference_exit_code': 0, 'scoring_exit_code': 0, 'identity': identity, 'fingerprint': canonical(identity),
            'tool_probe': coverage_summary(),
            'expected_episodes': 2, 'expected_turns': 2, 'observed_turns': 2, 'completed_turns': 2}]}
    receipt = {'schema': 'ama-main-acceptance-v1', 'event': 'push', 'ref': 'refs/heads/main',
        'head_sha': 'f'*40, 'source_sha256': 'b'*64, 'report_sha256': p._sha(encoded(report)),
        'site_config_sha256': p._sha(site.read_bytes()), 'enabled_benchmarks': ['mimic-cdm'],
        'candidate_manifest_sha256': d.candidate_identity_sha256(manifest), 'run_id': 10, 'run_attempt': 1,
        'candidate_name': config.candidate,
        'trigger_run_id': 9, 'trigger_run_attempt': 1}
    return shared, config, candidate_state, manifest, report, receipt


def validate(values):
    shared, config, _, manifest, report, receipt = values
    return p.validate_acceptance(shared, encoded(receipt), encoded(report), config, manifest, current_main='f'*40)


def test_complete_current_main_sample_binds_exact_tools_identity(accepted):
    identity = validate(accepted)
    assert identity['tools_image_id'] == 'sha256:' + '1'*64
    assert identity['data'] == accepted[3]['data']


def test_old_candidate_config_and_server_shape_remain_compatible(accepted):
    _, candidate, state, *_ = accepted
    old_shape = candidate.model_dump(by_alias=True, exclude={'control_directory'})
    assert d._fingerprint(candidate) == d._sha(d._json(old_shape))
    assert 'control_directory' not in json.loads((state / 'server.json').read_text())


@pytest.mark.parametrize('field', ['protocol', 'data', 'tool_schema_sha256', 'code_sha'])
def test_candidate_metadata_cannot_replace_registered_identity(accepted, field):
    shared, candidate, state, manifest, report, receipt = deepcopy(accepted)
    manifest[field] = {} if field == 'data' else 'forged'
    candidate_hash = d.candidate_identity_sha256(manifest)
    receipt['candidate_manifest_sha256'] = candidate_hash
    row = report['benchmarks'][0]
    row['identity']['candidate_manifest_sha256'] = candidate_hash
    row['fingerprint'] = canonical(row['identity'])
    receipt['report_sha256'] = p._sha(encoded(report))
    with pytest.raises(RemoteError):
        validate((shared, candidate, state, manifest, report, receipt))


@pytest.mark.parametrize('mutation', ['pr', 'old-main', 'partial', 'cancelled', 'reassessed',
    'wrong-tools', 'wrong-source', 'bad-check', 'retry', 'short-count', 'extra-task', 'bad-fingerprint'])
def test_forged_or_mixed_acceptance_is_rejected_even_with_new_digest(accepted, mutation):
    shared, config, state, manifest, report, receipt = accepted
    report, receipt = deepcopy(report), deepcopy(receipt)
    row = report['benchmarks'][0]
    if mutation == 'pr': receipt['event'] = 'pull_request'
    elif mutation == 'old-main': receipt['head_sha'] = 'e'*40
    elif mutation == 'partial': report['benchmarks'] = []
    elif mutation == 'cancelled': row['stopping_category'] = 'cancelled'
    elif mutation == 'reassessed': report['assessment'] = {'kind': 'post_hoc_no_model_calls'}
    elif mutation == 'wrong-tools': row['identity']['tools_release_sha256'] = '0'*64
    elif mutation == 'wrong-source': row['identity']['source_sha256'] = '0'*64
    elif mutation == 'bad-check': row['checks']['tools_and_cleanup_ok'] = False
    elif mutation == 'retry': row['identity']['recovery_policy'] = {'max_episode_attempts': 2}
    elif mutation == 'short-count': row['completed_turns'] = 1
    elif mutation == 'extra-task': report['benchmarks'].append(deepcopy(row))
    row['fingerprint'] = '0'*64 if mutation == 'bad-fingerprint' else canonical(row['identity'])
    receipt['report_sha256'] = p._sha(encoded(report))
    with pytest.raises(RemoteError):
        validate((shared, config, state, manifest, report, receipt))


def test_enabled_set_comes_from_operator_config_not_receipt(accepted):
    shared, *_ = accepted
    path = Path(shared.site_config_file)
    site = json.loads(path.read_text()); site['benchmarks']['pathvqa']['enabled'] = True
    path.write_bytes(encoded(site))
    accepted[-1]['site_config_sha256'] = p._sha(path.read_bytes())
    with pytest.raises(RemoteError, match='acceptance_receipt_invalid'):
        validate(accepted)


def github_fixture(accepted, monkeypatch):
    shared, _, _, _, report, receipt = accepted
    evidence = p.GitHubEvidence(shared)
    run = {'event': 'workflow_run', 'head_branch': 'main', 'head_sha': 'f'*40,
        'status': 'completed', 'conclusion': 'success', 'run_attempt': 1,
        'path': '.github/workflows/regression.yml'}
    trigger = {**run, 'event': 'push', 'path': '.github/workflows/ci.yml'}
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w') as archive:
        archive.writestr('acceptance.json', encoded(receipt))
        archive.writestr('report.json', encoded(report))
    content = stream.getvalue()
    objects = {'/git/ref/heads/main': {'object': {'sha': 'f'*40}}, '/actions/runs/10': run,
        '/actions/runs/9': trigger, '/actions/runs/10/artifacts?per_page=100': {
            'artifacts': [{'name': 'ama-main-acceptance', 'id': 99, 'expired': False,
                           'digest': 'sha256:' + p._sha(content)}]}}
    monkeypatch.setattr(evidence, 'json', lambda path: objects[path])
    monkeypatch.setattr(evidence, 'archive', lambda artifact: content)
    return evidence, objects


def test_github_hosted_artifact_must_match_local_bytes(accepted, monkeypatch):
    evidence, _ = github_fixture(accepted, monkeypatch)
    assert evidence.verify(encoded(accepted[-1]), encoded(accepted[-2])) == 'f'*40
    with pytest.raises(RemoteError, match='github_artifact_contents_mismatch'):
        evidence.verify(encoded(accepted[-1]), encoded({**accepted[-2], 'extra': 'forged'}))


@pytest.mark.parametrize('mutation', ['pr-run', 'old-main', 'failure', 'attempt', 'wrong-workflow', 'expired', 'digest'])
def test_github_run_provenance_fails_closed(accepted, monkeypatch, mutation):
    evidence, objects = github_fixture(accepted, monkeypatch)
    run = objects['/actions/runs/10']
    artifact = objects['/actions/runs/10/artifacts?per_page=100']['artifacts'][0]
    if mutation == 'pr-run': objects['/actions/runs/9']['event'] = 'pull_request'
    elif mutation == 'old-main': objects['/git/ref/heads/main']['object']['sha'] = 'e'*40
    elif mutation == 'failure': run['conclusion'] = 'failure'
    elif mutation == 'attempt': run['run_attempt'] = 2
    elif mutation == 'wrong-workflow': run['path'] = '.github/workflows/untrusted.yml'
    elif mutation == 'expired': artifact['expired'] = True
    elif mutation == 'digest': artifact['digest'] = 'sha256:' + '0'*64
    with pytest.raises(RemoteError):
        evidence.verify(encoded(accepted[-1]), encoded(accepted[-2]))


def promotion_inputs(accepted, tmp_path, monkeypatch):
    shared, candidate, candidate_state, _, report, receipt = accepted
    paths = {}
    for key, value in [('receipt_path', receipt), ('report_path', report),
                        ('candidate_config_path', candidate.model_dump(by_alias=True))]:
        paths[key] = tmp_path / (key + '.json'); paths[key].write_bytes(encoded(value))
    paths['candidate_state'] = candidate_state
    monkeypatch.setattr(p.GitHubEvidence, 'verify', lambda *a: 'f'*40)
    monkeypatch.setattr(p.GitHubEvidence, 'json', lambda *a: {'object': {'sha': 'f'*40}})
    monkeypatch.setattr(p, '_check_drain_image', lambda *a: None)
    return shared, tmp_path / 'shared', paths


def test_first_promotion_and_same_identity_are_idempotent(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    first = p.promote(shared, state, **paths)
    before = (state / 'current.json').read_bytes()
    assert first['status'] == 'promoted'
    client = json.loads((state / 'client.json').read_text())
    assert client['base_url'] == 'http://127.0.0.1:18100'
    assert client['environment_id'] == 'candidate-shared-dev'
    assert client['token_env'] == 'TEST_SHARED_TOKEN'
    assert not {'token', 'authorization', 'api_key'} & client.keys()
    assert all(value != 'synthetic' for value in client.values())
    assert not (state / 'control/maintenance.json').exists()
    monkeypatch.setattr(d, 'deploy', lambda *a: pytest.fail('same identity must not restart tools'))
    assert p.promote(shared, state, **paths)['status'] == 'unchanged'
    assert (state / 'current.json').read_bytes() == before
    (state / 'control/maintenance.json').write_bytes(encoded({'nonce': 'a'*32}))
    with pytest.raises(RemoteError, match='shared_maintenance_pending'):
        p.promote(shared, state, **paths)


def test_accepted_candidate_survives_health_refresh_then_actual_promotion(accepted, tmp_path, monkeypatch):
    _, candidate, candidate_state, manifest, *_ = accepted
    before = (candidate_state / 'manifest.json').read_bytes()
    refreshed = d.status(candidate, candidate_state)
    assert 'health_checked_at' in refreshed
    assert (candidate_state / 'manifest.json').read_bytes() == before
    assert d.candidate_identity_sha256(refreshed) == d.candidate_identity_sha256(manifest)
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    assert p.promote(shared, state, **paths)['status'] == 'promoted'


def test_failed_current_candidate_health_still_prevents_promotion(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    def unavailable(*args, **kwargs):
        raise RemoteError('candidate_not_ready')
    monkeypatch.setattr(d, '_ready', unavailable)
    with pytest.raises(RemoteError, match='candidate_not_ready'):
        p.promote(shared, state, **paths)
    assert not (state / 'current.json').exists()
    assert json.loads((accepted[2] / 'health.json').read_text())['status'] == 'not_ready'


@pytest.mark.parametrize('field', ['code_sha', 'images', 'data', 'tool_schema_sha256', 'config_sha256', 'files'])
def test_health_projection_does_not_hide_real_deployment_drift(accepted, field):
    manifest = deepcopy(accepted[3])
    manifest[field] = 'changed'
    assert d.candidate_identity_sha256(manifest) != d.candidate_identity_sha256(accepted[3])
    with pytest.raises(RemoteError):
        validate((*accepted[:3], manifest, *accepted[4:]))


@pytest.mark.parametrize('probe', [None, {}, {'status': 'passed'}])
def test_legacy_or_partial_tool_probe_is_not_accepted(accepted, probe):
    values = list(deepcopy(accepted))
    values[4]['benchmarks'][0]['tool_probe'] = probe
    values[5]['report_sha256'] = p._sha(encoded(values[4]))
    with pytest.raises(RemoteError, match='tool_probe_coverage_incomplete'):
        validate(values)


def test_busy_sessions_abort_before_down_and_leave_current_intact(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    p.promote(shared, state, **paths)
    current = p._read_pointer(state, 'current')
    before = (state / 'current.json').read_bytes()
    client_before = (state / 'client.json').read_bytes()
    def busy_status(*args, **kwargs):
        nonce = json.loads((state / 'control/maintenance.json').read_text())['nonce']
        (state / 'control/status.json').write_bytes(encoded({'schema': 'ama-tools-control-v1',
            'maintenance': nonce, 'active_sessions': 1, 'closed': False, 'cleanup_failures': 0}))
    monkeypatch.setattr(d, 'status', busy_status)
    monkeypatch.setattr(d, 'stop', lambda *a: pytest.fail('must not stop busy service'))
    with pytest.raises(RemoteError, match='shared_sessions_not_drained'):
        p._change(shared, state, current, current, deploy_new=False)
    assert (state / 'current.json').read_bytes() == before
    assert (state / 'client.json').read_bytes() == client_before
    assert not (state / 'control/maintenance.json').exists()


@pytest.mark.parametrize('rollback_fails', [False, True])
def test_failed_health_restores_exact_previous_or_records_failed_rollback(accepted, tmp_path, monkeypatch, rollback_fails):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    p.promote(shared, state, **paths)
    current = p._read_pointer(state, 'current')
    before = (state / 'current.json').read_bytes()
    client_before = (state / 'client.json').read_bytes()
    target = deepcopy(current); target['directory'] = str(state / 'versions' / 'new')
    monkeypatch.setattr(p, '_drain', lambda *a: None)
    stopped, restored = [], []
    original_stop = d.stop
    monkeypatch.setattr(d, 'stop', lambda config, directory: (stopped.append(str(directory)), original_stop(config, directory))[1])
    def failed_ready(*a, **k): raise RemoteError('candidate_not_ready')
    monkeypatch.setattr(d, '_ready', failed_ready)
    original_restore = p._restore
    def restore(value):
        restored.append(deepcopy(value))
        if not rollback_fails:
            monkeypatch.setattr(d, '_ready', lambda *a, **k: None)
        original_restore(value)
    monkeypatch.setattr(p, '_restore', restore)
    with pytest.raises(RemoteError):
        p._change(shared, state, current, target, deploy_new=True)
    assert restored == [current]
    assert stopped[0] == current['directory']
    assert (state / 'current.json').read_bytes() == before
    assert (state / 'client.json').read_bytes() == client_before
    assert (state / 'control/maintenance.json').exists() is rollback_fails
    operation = json.loads((state / 'last-operation.json').read_text())
    assert operation['status'] == 'failed'
    assert operation['category'] == ('shared_rollback_failed' if rollback_fails else 'shared_change_failed')


def test_main_changed_while_draining_never_stops_current(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    p.promote(shared, state, **paths)
    current = p._read_pointer(state, 'current')
    monkeypatch.setattr(p, '_drain', lambda *a: None)
    monkeypatch.setattr(d, 'stop', lambda *a: pytest.fail('stale main must not stop current service'))
    def stale(): raise RemoteError('stale_main_acceptance')
    with pytest.raises(RemoteError, match='stale_main_acceptance'):
        p._change(shared, state, current, current, deploy_new=False, before_switch=stale)
    assert not (state / 'control/maintenance.json').exists()


def test_explicit_rollback_restores_owned_previous_endpoint(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    p.promote(shared, state, **paths)
    original = p._read_pointer(state, 'current')
    client = (state / 'client.json').read_bytes()
    target = deepcopy(original); target['directory'] = str(state / 'versions' / 'next')
    monkeypatch.setattr(p, '_drain', lambda *a: None)
    assert p._change(shared, state, original, target, deploy_new=True)['status'] == 'promoted'
    assert p.rollback(shared, state)['status'] == 'rolled_back'
    assert p._read_pointer(state, 'current') == original
    assert p._read_pointer(state, 'previous') == target
    assert (state / 'client.json').read_bytes() == client


def test_operator_state_cannot_be_a_world_writable_run_mount(tmp_path):
    state = tmp_path / 'shared'; state.mkdir(); state.chmod(0o777)
    with pytest.raises(RemoteError, match='private_operator_state_required'):
        with p._lock(state):
            pytest.fail('untrusted container output cannot own shared state')


def test_operator_config_cannot_come_from_checkout_or_user_home(tmp_path):
    path = tmp_path / 'config.json'; path.write_text('{}')
    with pytest.raises(RemoteError, match='root_owned_operator_config_required'):
        p.load_operator_config(path)


def test_reconcile_waits_without_main_acceptance_and_never_deploys(accepted, tmp_path, monkeypatch):
    shared = accepted[0].model_copy(update={'candidates_directory': str(tmp_path / 'candidates')})
    monkeypatch.setattr(p.GitHubEvidence, 'json', lambda self, path:
        {'object': {'sha': 'f'*40}} if path == '/git/ref/heads/main' else {'workflow_runs': []})
    monkeypatch.setattr(p, 'promote', lambda *a, **k: pytest.fail('no acceptance must not deploy'))
    result = p.reconcile(shared, tmp_path / 'shared')
    assert result['status'] == 'waiting' and result['shared_promotion'] == 'not_run'


def test_reconcile_uses_verified_artifact_and_fixed_candidate_root(accepted, tmp_path, monkeypatch):
    shared, candidate, candidate_state, _, _, receipt = accepted
    receipt['candidate_name'] = candidate.candidate
    root = tmp_path / 'candidates'
    folder = root / candidate.candidate; folder.mkdir(parents=True)
    (folder / 'config.json').write_bytes(encoded(candidate.model_dump(by_alias=True)))
    shutil.copytree(candidate_state, folder / 'state')
    shared = shared.model_copy(update={'candidates_directory': str(root)})
    evidence, objects = github_fixture(accepted, monkeypatch)
    objects['/actions/workflows/regression.yml/runs?branch=main&status=success&per_page=20'] = {
        'workflow_runs': [{**objects['/actions/runs/10'], 'id': 10},
                          {**objects['/actions/runs/10'], 'id': 11}]}
    # A later successful PR coordinator has no main acceptance artifact.
    objects['/actions/runs/11/artifacts?per_page=100'] = {'artifacts': []}
    monkeypatch.setattr(p, 'GitHubEvidence', lambda *a: evidence)
    calls = []
    monkeypatch.setattr(p, 'promote', lambda config, state, **kwargs: calls.append(kwargs) or {'status': 'promoted'})
    assert p.reconcile(shared, tmp_path / 'shared')['status'] == 'promoted'
    assert calls[0]['candidate_state'] == folder / 'state'
    assert calls[0]['receipt_path'].read_bytes() == encoded(receipt)
    assert calls[0]['report_path'].read_bytes() == encoded(accepted[-2])


def test_client_publish_failure_restores_previous_descriptor(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    p.promote(shared, state, **paths)
    current = p._read_pointer(state, 'current')
    before = (state / 'client.json').read_bytes()
    target = deepcopy(current); target['directory'] = str(state / 'versions' / 'publish-failure')
    monkeypatch.setattr(p, '_drain', lambda *a: None)
    original_write = p._write
    failed = False
    def fail_once(path, value):
        nonlocal failed
        if path == state / 'client.json' and not failed:
            failed = True
            raise OSError('synthetic descriptor publication failure')
        return original_write(path, value)
    monkeypatch.setattr(p, '_write', fail_once)
    with pytest.raises(OSError, match='publication'):
        p._change(shared, state, current, target, deploy_new=True)
    assert p._read_pointer(state, 'current') == current
    assert (state / 'client.json').read_bytes() == before
    assert not (state / 'control/maintenance.json').exists()


def test_shared_client_rejects_endpoint_changes(accepted, tmp_path, monkeypatch):
    shared, state, paths = promotion_inputs(accepted, tmp_path, monkeypatch)
    p.promote(shared, state, **paths)
    current = p._read_pointer(state, 'current')
    with pytest.raises(RemoteError):
        p._client_descriptor(shared.model_copy(update={'host_port': 18101}), current)
