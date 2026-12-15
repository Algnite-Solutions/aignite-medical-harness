import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ama.regression import ci
from ama.regression.config import Site, RegressionError
from tests.support.remote_tools import environment


def event(kind='pull_request'):
    return {'action': 'completed', 'repository': {'private': True, 'id': 1, 'full_name': 'org/repo'},
        'workflow_run': {'name': 'CI', 'conclusion': 'success', 'id': 100, 'run_attempt': 1, 'event': kind,
            'head_repository': {'full_name': 'org/repo'}, 'head_sha': 'a'*40, 'head_branch': 'main',
            'pull_requests': [{'number': 20, 'head': {'sha': 'a'*40, 'repo': {'id': 1}},
                              'base': {'sha': 'b'*40, 'repo': {'id': 1}, 'ref': 'main'}}]}}


def test_identity_binds_pr_head_and_base_not_merge():
    result = ci.identity('workflow_run', event(), run_id='201', run_attempt='2')
    assert result['head_sha'] == 'a'*40 and result['base_sha'] == 'b'*40
    assert result['ref'] == 'refs/pull/20/head'
    assert result['trigger_run_id'] == '100' and result['run_id'] == '201'


@pytest.mark.parametrize('mutation', [
    lambda e: e['repository'].update(private=False),
    lambda e: e['workflow_run']['head_repository'].update(full_name='fork/repo'),
    lambda e: e['workflow_run']['pull_requests'][0]['head']['repo'].update(id=99),
    lambda e: e['workflow_run'].update(event='pull_request_target'),
    lambda e: e['workflow_run'].update(head_sha='branch; echo secret'),
    lambda e: e['workflow_run']['pull_requests'][0]['head'].update(sha='c'*40),
    lambda e: e['workflow_run']['pull_requests'][0]['base'].update(ref='other'),
    lambda e: e['workflow_run'].update(name='untrusted'),
])
def test_private_internal_event_fail_closed(mutation):
    value = event(); mutation(value)
    with pytest.raises(RegressionError): ci.identity('workflow_run', value, run_id='1', run_attempt='1')


def test_main_and_manual_identity():
    main = ci.identity('workflow_run', event('push'), run_id='1', run_attempt='1')
    assert main['event'] == 'push' and main['base_sha'] is None
    manual = {'repository': event()['repository'], 'ref': 'refs/heads/main', 'head_sha': 'a'*40}
    assert ci.identity('workflow_dispatch', manual, run_id='1', run_attempt='1')['event'] == 'workflow_dispatch'
    manual['ref'] = 'refs/heads/other'
    with pytest.raises(RegressionError): ci.identity('workflow_dispatch', manual, run_id='1', run_attempt='1')


def test_public_dispatch_only_accepts_project_main_commit(monkeypatch):
    head = 'a' * 40
    monkeypatch.setenv('GITHUB_SHA', head)
    repo = {'private': False, 'id': 1362133987, 'full_name': 'Algnite-Solutions/aignite-medical-harness'}
    manual = {'repository': repo, 'ref': 'refs/heads/main'}
    selected = ci.dispatch_target(manual, head)
    assert ci.identity('workflow_dispatch', selected, run_id='1', run_attempt='1')['head_sha'] == head
    with pytest.raises(RegressionError):
        ci.dispatch_target(manual, head, 20)
    with pytest.raises(RegressionError):
        ci.dispatch_target(manual, 'b' * 40)
    with pytest.raises(RegressionError):
        ci.dispatch_target({**manual, 'ref': 'refs/heads/other'}, head)
    with pytest.raises(RegressionError):
        ci.dispatch_target({**manual, 'repository': {**repo, 'id': 2}}, head)
    with pytest.raises(RegressionError):
        ci.identity('workflow_run', {**event(), 'repository': repo}, run_id='1', run_attempt='1')


def test_manual_pr_resolves_exact_head_through_github(monkeypatch):
    import io
    manual = {'repository': event()['repository'], 'ref': 'refs/heads/main'}
    pr = {**event()['workflow_run']['pull_requests'][0], 'state': 'open'}
    monkeypatch.setenv('AMA_PROGRESS_GITHUB_TOKEN', 'synthetic-token')
    seen = []
    def fetch(request, **kwargs):
        seen.append((request.full_url, kwargs))
        return io.StringIO(json.dumps(pr))
    monkeypatch.setattr(ci.urllib.request, 'urlopen', fetch)
    selected = ci.dispatch_target(manual, 'a'*40, 20)
    result = ci.identity('workflow_dispatch', selected, run_id='1', run_attempt='1')
    assert result['event'] == 'workflow_dispatch'
    assert result['pull_request_number'] == 20 and result['ref'] == 'refs/pull/20/head'
    assert result['head_sha'] == 'a'*40 and result['base_sha'] == 'b'*40
    assert seen == [('https://api.github.com/repos/org/repo/pulls/20', {'timeout': 15})]
    assert 'selected_pull_request' not in manual
    for change in ('fork', 'closed', 'moved', 'wrong-base'):
        value = copy.deepcopy(selected)
        target = value['selected_pull_request']
        if change == 'fork': target['head']['repo']['id'] = 99
        if change == 'closed': target['state'] = 'closed'
        if change == 'moved': target['head']['sha'] = 'c'*40
        if change == 'wrong-base': target['base']['ref'] = 'other'
        with pytest.raises(RegressionError):
            ci.identity('workflow_dispatch', value, run_id='1', run_attempt='1')


def test_manual_main_needs_no_github_request(monkeypatch):
    manual = {'repository': event()['repository'], 'ref': 'refs/heads/main'}
    monkeypatch.setattr(ci.urllib.request, 'urlopen', lambda *a, **kw: pytest.fail('unexpected request'))
    selected = ci.dispatch_target(manual, 'a'*40)
    assert ci.identity('workflow_dispatch', selected, run_id='1', run_attempt='1')['base_sha'] is None
    for number in (-1, True, '20'):
        with pytest.raises(RegressionError): ci.dispatch_target(manual, 'a'*40, number)


def site():
    return Site.model_validate({'schema': 'ama-regression-site-v1', 'benchmarks': {
        'mimic-cdm': {'enabled': True, 'view': 'interactive'}, 'mimic-cxr': {'enabled': True},
        'pathvqa': {'enabled': False}, 'rocov2': {'enabled': False}}})


def test_scope_explicit_disabled_and_manual_only_full():
    chosen, enabled, selected = ci.select(site(), 'mimic-cxr', 'full', 'workflow_dispatch')
    assert selected == ['mimic-cxr'] and len(enabled) == 2
    assert [n for n, e in chosen.benchmarks.items() if e.enabled] == selected
    for benchmark, suite, trigger in [('rocov2', 'sample', 'workflow_dispatch'),
                                      ('all', 'full', 'push'), ('pathvqa', 'sample', 'pull_request')]:
        with pytest.raises(RegressionError): ci.select(site(), benchmark, suite, trigger)
    assert all(e.inference is None for e in chosen.benchmarks.values())


def test_nas_allowlist_rejects_escape_and_symlink(tmp_path):
    root = tmp_path/'nas'; root.mkdir()
    assert ci.within(root/'images', [root]) == root/'images'
    with pytest.raises(RegressionError): ci.within(root/'..'/'private', [root])
    link = root/'link'; link.symlink_to(tmp_path)
    with pytest.raises(ValueError): ci.within(link/'file', [root])


def test_public_projection_does_not_leak_untrusted_text_and_uses_original_identity():
    context = {'selected_benchmarks': ['mimic-cxr']}
    identity = {'suite': 'sample', 'benchmark': 'mimic-cxr', 'source_sha256': 'a'*64,
                'tools_release_sha256': None, 'image_id': 'sha256:'+'b'*64, 'recovery_policy': None,
                'secret': 'PATIENT PRIVATE /path/token'}
    raw = {'suite': 'sample', 'status': 'incomplete', 'acceptance': 'not_passed',
        'patient': 'SECRET', 'benchmarks': [{'benchmark': 'mimic-cxr', 'status': 'failed',
            'category': 'SECRET', 'error': 'PATIENT PRIVATE /path/token', 'identity': identity,
            'fingerprint': 'f'*64, 'clinical_scores': {'arbitrary': 'SECRET'},
            'checks': {'all_turns_processed': False, 'secret': 'SECRET'},
            'output_diagnostics': {'parsed_decisions': 5, 'secret': 'SECRET'}}]}
    before = copy.deepcopy(raw)
    result = ci.public_report(raw, context)
    text = json.dumps(result)
    assert 'SECRET' not in text and 'PATIENT' not in text and '/path/token' not in text
    assert result['benchmarks'][0]['fingerprint'] == 'f'*64
    assert result['benchmarks'][0]['identity']['tools_release_sha256'] is None
    item = result['benchmarks'][0]
    assert 'output_diagnostics' not in item and 'output_checks' not in item
    assert raw == before


def test_missing_report_and_cancellation_are_red(tmp_path):
    for raw in [{'status': 'running'}, {'status': 'cancelled', 'acceptance': 'not_passed'}]:
        result = ci.public_report(raw, {'selected_benchmarks': ['pathvqa']})
        ci.publish_public(tmp_path, result)
        assert result['status'] == 'incomplete' and result['acceptance'] == 'not_passed'
        assert 'failures="1"' in (tmp_path/'junit.xml').read_text()


def test_ci_projection_keeps_complete_tool_coverage_without_private_trace():
    from ama.remote_tools.probes import coverage_summary
    summary = coverage_summary(call_count=9, session_count=7)
    row = {'benchmark': 'mimic-cdm', 'status': 'passed', 'category': 'accepted', 'tool_probe': summary,
           'private_trace': 'PRIVATE case ID and result text'}
    result = ci.public_report({'benchmarks': [row]}, {'selected_benchmarks': ['mimic-cdm']})
    assert result['benchmarks'][0]['tool_probe'] == summary
    assert 'PRIVATE' not in json.dumps(result)
    row['tool_probe'] = {**summary, 'private_arguments': 'PRIVATE'}
    result = ci.public_report({'benchmarks': [row]}, {'selected_benchmarks': ['mimic-cdm']})
    assert result['benchmarks'][0]['tool_probe'] == {'status': 'failed'}
    assert 'PRIVATE' not in json.dumps(result)


@pytest.mark.parametrize('category', ['source_ci_not_passed', 'cancelled', 'candidate_cleanup_failed'])
def test_junit_preserves_coordinator_failure_after_benchmarks_pass(tmp_path, category):
    import xml.etree.ElementTree as ET
    ci.publish_public(tmp_path, {'status': 'incomplete', 'acceptance': 'not_passed', 'category': category,
        'benchmarks': [{'benchmark': 'mimic-cxr', 'status': 'passed', 'category': 'accepted'}]})
    suite = ET.parse(tmp_path / 'junit.xml').getroot()
    assert suite.get('tests') == '2' and suite.get('failures') == '1'
    assert suite.find("testcase[@name='coordinator']/failure").get('message') == category


def test_tool_change_diff_uses_pinned_commit_and_allowlisted_paths(monkeypatch):
    seen = []
    monkeypatch.setattr(ci.subprocess, 'run', lambda command, **kw: seen.append(command) or SimpleNamespace(stdout='src/ama/tools.py\n'))
    assert ci.pin_changes(Path('/repo'), 'b'*40, 'a'*40)
    assert seen[0][5:7] == ['b'*40, 'a'*40]
    with pytest.raises(RegressionError): ci.pin_changes(Path('/repo'), None, 'a'*40)


def test_remote_command_quotes_paths_and_keeps_tokens_out_of_command(monkeypatch):
    seen = []
    monkeypatch.setattr(ci.subprocess, 'run', lambda command, **kw: seen.append((command, kw)) or SimpleNamespace(stdout='{}'))
    cfg = {'ssh_host': 'spark-ci', 'python': '/opt/ama operator/python', 'ssh_config': '/private/operator/ssh'}
    ci.remote(cfg, {'token_file': '/private/TOKEN', 'config': {}})
    cmd, kw = seen[0]
    assert cmd[:3] == ['ssh', '-F', '/private/operator/ssh']
    assert 'TOKEN' not in cmd[-1] and 'TOKEN' in kw['input']
    assert "'/opt/ama operator/python'" in cmd[-1]
    with pytest.raises(RegressionError): ci.remote({**cfg, 'ssh_host': '-oProxyCommand=bad'}, {})


def test_dgx_candidate_runs_locally_without_ssh(monkeypatch):
    seen = []
    monkeypatch.setattr(ci.subprocess, 'run', lambda command, **kw: seen.append((command, kw)) or SimpleNamespace(stdout='{}'))
    cfg = {'transport': 'local', 'python': '/home/aignitelab/ama-ci-runtime/venv/bin/python'}
    payload = {'token_file': '/private/candidate.token', 'action': 'status'}
    assert ci.remote(cfg, payload) == {}
    command, kwargs = seen[0]
    assert command == [cfg['python'], '-c', ci.REMOTE]
    assert '/private/candidate.token' not in command
    assert json.loads(kwargs['input']) == payload
    with pytest.raises(RegressionError): ci.remote({**cfg, 'transport': 'unexpected'}, payload)


def test_retention_only_completed_owned_directories(tmp_path):
    for name, marker in [('1-1', {'finished_at': 1}), ('2-1', None),
                         ('3-1', {'finished_at': 1, 'candidate_retained': True}),
                         ('not-owned', {'finished_at': 1})]:
        folder = tmp_path/name; folder.mkdir()
        if marker: (folder/'finished.json').write_text(json.dumps(marker))
    ci.retain_30_days(tmp_path, now=31*86400)
    assert not (tmp_path/'1-1').exists()
    assert all((tmp_path/n).exists() for n in ['2-1', '3-1', 'not-owned'])


def test_workflow_runs_on_demand_with_trusted_main_and_no_raw_upload():
    text = Path('.github/workflows/regression.yml').read_text()
    assert 'workflow_dispatch:' in text and 'pull_request:' in text
    assert 'workflow_run:' not in text and 'types: [completed]' not in text
    assert 'github.event.repository.private == true' in text
    assert "github.repository_id == '1362133987' && inputs.pull_request == 0" in text
    assert 'github.ref == \'refs/heads/main\'' in text
    assert 'queue: max' in text and 'cancel-in-progress: false' in text
    assert 'ref: refs/heads/main' in text and 'target-${{ github.run_id }}-${{ github.run_attempt }}' in text
    assert 'pull_request_target:' not in text
    assert '--pull-request "$TARGET_PR"' in text
    assert 'runs-on: [self-hosted, Linux, ARM64, ama-dgx]' in text
    assert 'AMA_CI_RUNTIME: /home/aignitelab/ama-ci-runtime' in text
    assert '/Users/leahai' not in text and 'ama-mini' not in text
    assert 'pip install' not in text and 'PYTHONPATH: ${{ github.workspace }}/trusted/src' in text
    paths = text.split('path: |')[1:]
    assert all('/private/' not in block.split('if-no-files-found:')[0] for block in paths)


def test_tools_pin_is_independent_and_legacy_release_unchanged(tmp_path, monkeypatch):
    from ama.regression import execution
    old = object()
    cfg = SimpleNamespace(tools_release_manifest=None, tools_release_sha256=None, platform='linux/arm64')
    assert execution.resolve_tools_release(cfg, tmp_path, old) is old
    cfg.tools_release_sha256 = 'a'*64
    with pytest.raises(RegressionError, match='tools_release_pin_incomplete'):
        execution.resolve_tools_release(cfg, tmp_path, old)
    cfg.tools_release_manifest = 'tools.json'
    seen = []
    monkeypatch.setattr(execution, 'read_release', lambda *a, **k: seen.append((a, k)) or 'independent-tools')
    assert execution.resolve_tools_release(cfg, tmp_path, old) == 'independent-tools'
    assert seen == [((tmp_path/'tools.json', 'a'*64), {'verify_archives': True, 'platform': 'linux/arm64'})]


def test_scope_precondition_failure_retains_red_public_report(tmp_path, monkeypatch):
    conf = tmp_path/'site.json'; bad = site().model_dump(by_alias=True)
    bad['inference']['thinking'] = False
    conf.write_text(json.dumps(bad))
    monkeypatch.setattr(ci, 'export_context', lambda *a: pytest.fail('invalid config must not build'))
    code = ci.run({'site_config': str(conf)}, {'event': 'push'}, tmp_path, tmp_path/'result')
    report = json.loads((tmp_path/'result/public/report.json').read_text())
    assert code == 2 and report['status'] == 'incomplete'
    assert not (tmp_path/'result/acceptance').exists()


def test_cancel_handler_preserves_keyboard_interrupt(monkeypatch):
    handlers = {}; alarms = []
    monkeypatch.setattr(ci.signal, 'signal', lambda sig, handler: handlers.setdefault(sig, handler))
    monkeypatch.setattr(ci.signal, 'alarm', lambda seconds: alarms.append(seconds))
    with pytest.raises(KeyboardInterrupt):
        with ci.cancellation(), ci.deadline(10800):
            handlers[ci.signal.SIGTERM]()
    assert alarms == [10800, 0]


@pytest.mark.parametrize('trigger,outcome,receipt,stopped', [
    ('push', 'passed', True, False), ('pull_request', 'passed', False, True),
    ('workflow_dispatch', 'passed', False, True), ('push', 'failed', False, True),
    ('push', 'cancelled', False, True), ('push', 'source_drift', False, True),
    ('push', 'source_ci_failed', False, True),
    ('push', 'source_ci_cancelled', False, True), ('push', 'candidate_cancelled', False, True),
    ('push', 'progress_unavailable', True, False),
    ('push', 'contract_failed', False, True),
])
def test_coordinator_build_run_cleanup_and_main_receipt(tmp_path, monkeypatch, trigger, outcome, receipt, stopped):
    from ama.regression.config import REGISTRY
    nas = tmp_path/'nas'; nas.mkdir()
    site_data = site().model_dump(by_alias=True); site_data['nas_root'] = str(nas)
    for name in ci.TASKS:
        spec = REGISTRY[name]
        site_data['benchmarks'][name]['sample'] = {
            'version': spec.sample_version, 'scorer': spec.scorer, 'model': None, 'budget': None,
            'inputs': {'directory': f'{name}/inputs', 'artifact_root': 'images', 'lock_sha256': 'a'*64},
            'evaluation': {'directory': f'{name}/evaluation', 'lock_sha256': 'b'*64,
                           'targets_file': f'{name}/targets.jsonl', 'rules_file': f'{name}/eval.json'}}
    site_file = tmp_path/'site.json'; site_file.write_text(json.dumps(site_data))
    models = tmp_path/'models.json'; models.write_text(json.dumps({'models': {'dgx-qwen36': {
        'base_url': 'http://10.214.105.106:8000/v1', 'model': 'qwen3.6', 'api_key_env': 'SYNTHETIC'}}}))
    execution = {'schema': 'ama-regression-execution-v1', 'model': 'dgx-qwen36',
        'model_config_file': str(models), 'thinking_adapter': 'qwen_chat_template',
        'release_manifest': '/old/release.json', 'release_sha256': 'a'*64,
        'platform': 'linux/arm64', 'source_directory': '/old/src', 'concurrency': 1,
        'budgets': {'sample': {n: {'max_calls_per_turn': 24 if n == 'mimic-cdm' else 1,
                                  'request_timeout_seconds': 60.0, 'max_run_seconds': 900.0} for n in ci.TASKS}}}
    execution_file = tmp_path/'execution.json'; execution_file.write_text(json.dumps(execution))
    operator = {'site_config': str(site_file), 'execution_config': str(execution_file), 'nas_root': str(nas),
                'allowed_input_roots': [str(nas)], 'allowed_artifact_roots': [str(nas)],
                'allowed_evaluation_roots': [str(nas)], 'tools': {}}
    monkeypatch.setattr(ci, 'bind_site', lambda s, base, suite: (s, nas))
    calls = []
    def export(repo, sha, output):
        calls.append(('export', sha)); (output/'src').mkdir(parents=True)
        (output/'src/ama/regression').mkdir(parents=True)
        (output/'src/ama/runner.py').write_text('pass\n')
        (output/'src/ama/regression/execution.py').write_text('pass\n')
    def build(context, output, platforms):
        calls.append(('build', platforms)); output.mkdir(); (output/'release.json').write_text('{}')
    def tools(*args):
        private = args[-1]
        ci.write(private/'candidate.json', {'candidate': 'candidate-ci-20-1'})
        if outcome == 'candidate_cancelled':
            ci.write(private/'candidate-operation.json', {'changed': True, 'payload': {'action': 'deploy'}})
            ci.signal.raise_signal(ci.signal.SIGTERM)
        return {'candidate_manifest': str(private/'candidate.json')}, {'action': 'deploy'}
    def execute(site_path, execution_path, output, suite, progress=None):
        cfg = json.loads(execution_path.read_text()); calls.append(('run', suite))
        assert cfg['concurrency'] == 4
        assert cfg['source_directory'].endswith('/context/src')
        for name, budget in cfg['budgets']['sample'].items():
            assert budget['request_timeout_seconds'] == 600 and budget['max_run_seconds'] == ci.SECONDS[name]
        if outcome == 'cancelled': raise KeyboardInterrupt
        source = ci.source_identity(Path(cfg['source_directory']))['sha256']
        report = {'suite': 'sample', 'status': 'passed' if outcome != 'failed' else 'incomplete',
            'acceptance': 'not_passed' if outcome == 'failed' else 'passed',
            'deployment_eligible': outcome not in {'failed', 'contract_failed'},
            'harness': {'source_sha256': '0'*64 if outcome == 'source_drift' else source},
            'benchmarks': [{'benchmark': n, 'status': 'passed', 'category': 'accepted'} for n in ci.TASKS]}
        output.mkdir(); ci.write(output/'report.json', report)
        return report
    monkeypatch.setattr(ci, 'export_context', export); monkeypatch.setattr(ci, 'build_images', build)
    monkeypatch.setattr(ci, 'prepare_candidate', tools); monkeypatch.setattr(ci, 'execute_suite', execute)
    monkeypatch.setattr(ci, 'remote', lambda cfg, payload: calls.append(('remote', payload['action'])))
    context = {'repository': 'org/repo', 'event': trigger, 'head_sha': 'a'*40, 'trigger_conclusion': 'success', 'run_id': '20', 'run_attempt': '1',
               'trigger_run_id': '19', 'trigger_run_attempt': '1'}
    if outcome == 'source_ci_failed': context['trigger_conclusion'] = 'failure'
    if outcome == 'source_ci_cancelled': context['trigger_conclusion'] = 'cancelled'
    if outcome == 'progress_unavailable':
        from contextlib import contextmanager
        class BrokenProgress:
            def update(self, *args, **kwargs): raise OSError('telemetry unavailable')
        @contextmanager
        def unavailable(*args):
            yield BrokenProgress()
        monkeypatch.setattr(ci, 'from_environment', unavailable)
    output = tmp_path/'20-1'
    code = ci.run(operator, context, tmp_path, output)
    assert (output/'acceptance/acceptance.json').exists() is receipt
    assert (('remote', 'stop') in calls) is stopped
    assert code == (0 if outcome in {'passed', 'progress_unavailable', 'contract_failed'} else 2)
    if outcome.startswith('source_ci_'):
        retained = json.loads((output/'public/report.json').read_text())
        assert retained['category'] == 'source_ci_not_passed' and retained['acceptance'] == 'not_passed'
    if outcome == 'candidate_cancelled':
        assert not any(call[0] == 'run' for call in calls)
    assert calls[:2] == [('export', 'a'*40), ('build', ['linux/arm64'])]
    if receipt:
        value = json.loads((output/'acceptance/acceptance.json').read_text())
        assert value['report_sha256'] == ci.digest(output/'acceptance/report.json')
        assert value['site_config_sha256'] == ci.digest(site_file)


@pytest.fixture
def ci_tools_server(environment):
    import threading
    from ama.remote_tools.service import ToolsHTTPServer
    server = ToolsHTTPServer(('127.0.0.1', 0), environment[2])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield environment, server.server_address[1]
    finally:
        server.shutdown(); server.server_close(); thread.join()


@pytest.mark.parametrize('changed', [False, True])
@pytest.mark.parametrize('remote_env', ['AMA_TOOLS_TOKEN', 'OTHER_LOCAL_SECRET'])
@pytest.mark.parametrize('transport', ['ssh', 'local'])
def test_candidate_reuse_or_deploy_has_explicit_release_and_state(
        tmp_path, monkeypatch, changed, remote_env, transport, ci_tools_server):
    from ama.deployment import CandidateConfig
    from tests.support.deployment import make_release
    release = make_release(tmp_path/'release')
    pinned = CandidateConfig.model_validate({'schema': 'ama-tools-candidate-v1',
        'candidate': 'candidate-pinned', 'code_sha': 'a'*40, 'release_manifest': str(release),
        'release_sha256': ci.digest(release), 'platform': 'linux/arm64',
        'data_directory': '/operator/data', 'registration_sha256': 'b'*64,
        'token_env': 'TOOLS_TOKEN', 'host_port': 18082})
    conf = tmp_path/'candidate.json'; ci.write(conf, pinned.model_dump(by_alias=True))
    published = tmp_path/'published'; published.mkdir()
    private = tmp_path/'123-1'/'private'; private.mkdir(parents=True)
    environment, port = ci_tools_server
    dataset, _, service, original_client = environment
    cfg = {'transport': transport, 'pinned_config': str(conf), 'pinned_state': '/operator/candidates/candidate-pinned/state',
           'pinned_release_manifest': str(release), 'remote_nas_root': '/remote/nas',
           'state_root': '/operator/candidates', 'token_file': '/operator/token',
           'candidate_port_base': 19000, 'candidate_port_count': 100,
           'base_url': f'http://127.0.0.1:{port}'}
    operator = {'tools': cfg, 'nas_root': str(tmp_path), 'releases_directory': str(published)}
    monkeypatch.setattr(ci, 'pin_changes', lambda *a: changed)
    if transport == 'local':
        monkeypatch.setattr(ci, 'publish_release', lambda *a: pytest.fail('local run must not write a NAS release'))
    monkeypatch.setenv('TOOLS_TOKEN', 'synthetic-token')
    monkeypatch.setenv('AMA_TOOLS_TOKEN', 'wrong-container-token')
    monkeypatch.setenv('OTHER_LOCAL_SECRET', 'wrong-unrelated-secret')
    import os
    before_environment = dict(os.environ)
    readiness = original_client.config.model_dump(by_alias=True)
    readiness.update(base_url='http://localhost:1', token_env=remote_env)
    before_readiness = copy.deepcopy(readiness)
    calls = []
    def remote(config, payload):
        calls.append(payload)
        return {'manifest': {'status': 'ready', 'code_sha': payload['config']['code_sha'],
                             'release_sha256': payload['config']['release_sha256']},
                'client': readiness}
    monkeypatch.setattr(ci, 'remote', remote)
    result, cleanup = ci.prepare_candidate(operator, tmp_path, 'a'*40, release.parent, ci.digest(release), private)
    assert result['tools_release_sha256'] == ci.digest(release)
    assert calls[0]['action'] == ('deploy' if changed else 'status')
    assert (cleanup is not None) == changed
    if changed:
        if transport == 'local':
            assert calls[0]['state'] == str(private / 'candidate' / 'state')
            assert calls[0]['config']['release_manifest'] == str(release)
        else:
            assert calls[0]['state'] == '/operator/candidates/candidate-ci-123-1/state'
            assert calls[0]['config']['release_manifest'] == '/remote/nas/published/ci-123-1/release.json'
        assert 19000 <= calls[0]['config']['host_port'] < 19100
    else:
        assert calls[0]['config']['host_port'] == 18082
        assert result['tools_release_manifest'] == str(release)
    assert 'TOOLS_TOKEN' not in json.dumps(calls[0].get('token', {}))
    tools = json.loads(Path(result['remote_tools']).read_text())
    assert Path(result['remote_tools']).stat().st_mode & 0o777 == 0o444
    assert tools == {**before_readiness, 'base_url': cfg['base_url'], 'token_env': 'TOOLS_TOKEN'}
    assert readiness == before_readiness
    assert dict(os.environ) == before_environment
    assert not any(value in Path(result['remote_tools']).read_text()
                   for value in ('synthetic-token', 'wrong-container-token', 'wrong-unrelated-secret'))
    # The regular probe and Agent runner both load this exact serialized config.
    from ama.remote_tools.cli import main as tools_main
    assert tools_main(['probe', '--config', result['remote_tools']]) == 0
    from ama.runner import execute
    from tests.support.fakes import FakeModel, call, calls as model_calls, decision
    model = FakeModel(model_calls(call('read', '{"count":2}', 'real-call')),
                      decision('t1', {'caption': 'synthetic'}, ['hpi', 'tool-data']),
                      decision('t2', {'caption': 'synthetic'}, ['later']))
    run = execute(dataset, model, episode_ids=['case-A'], runs_root=tmp_path/'runs',
                  remote_tools=result['remote_tools'])
    assert json.loads((run/'manifest.json').read_text())['tool_status'] == 'ok'
    assert not service.sessions
    assert dict(os.environ) == before_environment and readiness == before_readiness
    # Other populated env names must never become fallback credentials.
    from ama.remote_tools.client import ClientConfig, RemoteClient
    from ama.remote_tools.protocol import RemoteError
    monkeypatch.delenv('TOOLS_TOKEN')
    with pytest.raises(RemoteError, match='token_missing'):
        RemoteClient(ClientConfig.model_validate(tools)).info()


def test_public_fingerprint_survives_all_known_execution_identity_fields():
    identity = {'suite': 'sample', 'benchmark': 'mimic-cdm', 'input_lock_sha256': '1'*64,
        'scoring_lock_sha256': '2'*64, 'scorer': 'open_qa', 'source_sha256': '3'*64,
        'image_id': 'sha256:'+'4'*64, 'release_sha256': '5'*64, 'model_config_sha256': '6'*64,
        'candidate_manifest_sha256': '7'*64, 'tools_release_sha256': '8'*64,
        'max_calls': 24, 'request_timeout_seconds': 300.0, 'concurrency': 4,
        'acceptance_policy_sha256': '9'*64, 'model_inventory_policy': 'required',
        'model_inventory_capability_evidence_sha256': None, 'recovery_policy': None,
        'regression_config_version': 'ama-regression-site-v1', 'output_contract_version': 3}
    raw = {'suite': 'sample', 'status': 'passed', 'acceptance': 'passed', 'benchmarks': [{
        'benchmark': 'mimic-cdm', 'status': 'passed', 'category': 'accepted',
        'identity': identity, 'fingerprint': ci.canonical(identity)}]}
    item = ci.public_report(raw, {'selected_benchmarks': ['mimic-cdm']})['benchmarks'][0]
    assert item['identity'] == identity
    assert ci.canonical(item['identity']) == item['fingerprint']


@pytest.mark.parametrize('changed_path', ['src/ama/importers/mimic_cdm.py', 'src/ama/data.py',
                                         'src/ama/medical_tools/new_tool.py'])
def test_shared_tools_dependencies_trigger_new_candidate(tmp_path, changed_path):
    import subprocess
    def git(*args):
        return subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=Fixture',
                               '-c', 'user.email=fixture@example.invalid', *args],
                              check=True, capture_output=True, text=True).stdout.strip()
    git('init', '-q')
    (tmp_path/'README.md').write_text('synthetic\n')
    git('add', '.'); git('commit', '-qm', 'base'); base = git('rev-parse', 'HEAD')
    path = tmp_path/changed_path; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('pass\n')
    git('add', '.'); git('commit', '-qm', 'dependency change'); head = git('rev-parse', 'HEAD')
    assert ci.pin_changes(tmp_path, base, head)
    (tmp_path/'README.md').write_text('documentation only\n')
    git('add', '.'); git('commit', '-qm', 'docs')
    assert not ci.pin_changes(tmp_path, head, git('rev-parse', 'HEAD'))


def test_ci_rejects_enabled_or_manually_selected_pathvqa():
    configured = site()
    configured.benchmarks['pathvqa'].enabled = True
    with pytest.raises(RegressionError):
        ci.select(configured, 'all', 'sample', 'workflow_dispatch')
    with pytest.raises(RegressionError):
        ci.select(site(), 'pathvqa', 'sample', 'workflow_dispatch')


def test_public_projection_keeps_cd_checks_and_only_required_contract_fields():
    checks = dict.fromkeys(ci.CHECKS, True)
    checks['output_contract_matches'] = False
    row = {'benchmark': 'mimic-cxr', 'checks': checks,
           'contract_checks': dict.fromkeys([*ci.CONTRACT_CHECKS, 'task_answer_valid',
                                           'strict_output_compliance'], True),
           'output_checks': {'task_answer_valid': False}, 'output_diagnostics': {'parsed_decisions': 5}}
    item = ci.public_report({'benchmarks': [row]},
                            {'selected_benchmarks': ['mimic-cxr']})['benchmarks'][0]
    assert item['checks'] == checks
    assert set(item['contract_checks']) == ci.CONTRACT_CHECKS
    assert 'output_checks' not in item and 'output_diagnostics' not in item
