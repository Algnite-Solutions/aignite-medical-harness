"""用可信 main 代码协调回归，待测代码只在 Docker 内执行。

配置和详细结果留在 DGX，GitHub 产物只包含白名单内的聚合信息。
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import time
import urllib.request

from .config import REGISTRY, RegressionError, Site
from .execution import ExecutionConfig, execute_suite, notify_progress, source_identity
from .inputs import canonical, digest, no_symlinks, read_json
from .layout import bind_site
from .progress import from_environment
from ..container_images import build_images, export_context, publish_release, read_release
from ..deployment import candidate_identity_sha256

TASKS = ('mimic-cdm', 'mimic-cxr')
# 2026-11-09 的 sample 实测触及 CDM 60 分钟和单次请求 300 秒上限。
SECONDS = {'mimic-cdm': 7200, 'mimic-cxr': 3600}
SAMPLE_REQUEST_TIMEOUT_SECONDS = 600
SAMPLE_SUITE_SECONDS = 12600
SHA = re.compile(r'^[a-f0-9]{40}$')
# The tools wheel shares the package/CLI with harness code. Conservatively rebuild
# for any package change rather than maintain an incomplete transitive import list.
TOOL_PATHS = ('src/ama/', 'pyproject.toml', 'deploy/', '.dockerignore')
CATEGORIES = {'accepted', 'decision_contract_invalid', 'environment_failure', 'model_output_truncated',
              'model_output_invalid', 'model_output_mixed', 'model_output_unknown', 'provider_rate_limited',
              'run_budget_exhausted', 'cancelled', 'cancelled_or_budget', 'preflight_failed',
              'candidate_identity_mismatch', 'candidate_tools_required', 'not_executed',
              'scope_not_configured', 'full_measured_budget_required', 'sample_measurement_not_accepted',
              'full_budget_below_measured_estimate', 'ci_precondition_failed', 'source_ci_not_passed',
              'candidate_cleanup_failed', 'tool_probe_assertion_failed', 'tool_probe_unsupported',
              'tool_probe_coverage_incomplete', 'tool_probe_budget_exhausted', 'candidate_probe_cleanup_failed',
              'token_missing', 'judge_configuration_invalid', 'scoring_failed'}
COUNTS = {'expected_episodes', 'expected_turns', 'observed_turns', 'completed_turns', 'model_calls',
          'failed_model_calls', 'judge_calls', 'http_429', 'wall_seconds'}
CHECKS = {'cohort_complete', 'manifest_episode_order_matches', 'manifest_cohort_matches',
          'execution_completed', 'no_explicit_stop', 'all_turns_processed', 'tools_and_cleanup_ok', 'model_transport_ok',
          'model_call_accounting', 'calls_within_limit', 'inference_exit_valid', 'scoring_completed', 'output_contract_matches'}
CONTRACT_CHECKS = {'all_decisions_present', 'citations_valid', 'summaries_present'}
HASH_KEYS = {'input_lock_sha256', 'scoring_lock_sha256', 'source_sha256', 'release_sha256',
             'model_config_sha256', 'judge_config_sha256', 'candidate_manifest_sha256', 'tools_release_sha256',
             'acceptance_policy_sha256', 'tool_probe_policy_sha256', 'scorer_implementation_sha256', 'inference_sha256', 'output_protocol_sha256'}


def require(condition, category='ci_precondition_failed'):
    if not condition:
        raise RegressionError(category)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    path.chmod(0o600)


def identity(event_name, event, *, run_id, run_attempt):
    """Never trust a PR title/ref as shell input or select the synthetic merge SHA."""
    repo = event['repository']
    require(str(run_id).isdigit() and str(run_attempt).isdigit())
    common = {'repository': repo['full_name'], 'run_id': str(run_id), 'run_attempt': str(run_attempt)}
    if event_name == 'workflow_run':
        require(repo.get('private') is True)
        run = event['workflow_run']
        require(event.get('action') == 'completed' and run.get('name') == 'CI')
        require(run['head_repository']['full_name'] == repo['full_name'])
        require(run.get('event') in {'pull_request', 'push'})
        head = run['head_sha']
        if run['event'] == 'pull_request':
            prs = run.get('pull_requests', [])
            require(len(prs) == 1)
            pr = prs[0]
            require(pr['head']['repo']['id'] == repo['id'] and pr['base']['repo']['id'] == repo['id'])
            require(pr['head']['sha'] == head and pr['base'].get('ref', 'main') == 'main')
            base = pr['base']['sha']
            ref = 'refs/pull/' + str(int(pr['number'])) + '/head'
        else:
            require(run['head_branch'] == 'main')
            base, ref = None, 'refs/heads/main'
        conclusion = run.get('conclusion')
        require(conclusion in {'success', 'failure', 'cancelled', 'timed_out', 'action_required', 'neutral', 'skipped', 'stale'})
        common.update(event=run['event'], ref=ref, head_sha=head, base_sha=base, trigger_conclusion=conclusion,
                      trigger_run_id=str(run['id']), trigger_run_attempt=str(run.get('run_attempt', 1)))
    elif event_name == 'workflow_dispatch':
        check_dispatch(event, event.get('head_sha'), event.get('selected_pull_request'))
        head = event.get('head_sha')  # 实际检出的 SHA；PR 还须与 GitHub 核对。
        common.update(event='workflow_dispatch', ref='refs/heads/main', head_sha=head, base_sha=None)
        if pr := event.get('selected_pull_request'):
            require(pr['state'] == 'open' and pr['base']['ref'] == 'main')
            require(pr['head']['repo']['id'] == repo['id'] and pr['base']['repo']['id'] == repo['id'])
            require(pr['head']['sha'] == head)
            common.update(ref=f"refs/pull/{pr['number']}/head", base_sha=pr['base']['sha'],
                          pull_request_number=pr['number'])
    else:
        raise RegressionError('ci_precondition_failed')
    require(isinstance(common['head_sha'], str) and SHA.fullmatch(common['head_sha']))
    require(common['base_sha'] is None or SHA.fullmatch(common['base_sha']))
    return common


def check_dispatch(event, head_sha, pull_request):
    require(event.get('ref') == 'refs/heads/main')
    repo = event['repository']
    if repo.get('private') is not True:
        # Only the project's public repository may test the dispatched main commit.
        require(repo.get('private') is False and repo.get('id') == 1362133987)
        require(not pull_request and head_sha == os.getenv('GITHUB_SHA', ''))


def dispatch_target(event, head_sha, pull_request=0):
    """查询仓库内的 PR，稍后核验其 head 是否与检出的版本一致。"""
    check_dispatch(event, head_sha, pull_request)
    require(type(pull_request) is int and pull_request >= 0)
    event = {**event, 'head_sha': head_sha}
    if pull_request:
        repository = event['repository']['full_name']
        require(re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository) is not None)
        token = os.environ['AMA_PROGRESS_GITHUB_TOKEN']
        request = urllib.request.Request(
            f'https://api.github.com/repos/{repository}/pulls/{pull_request}',
            headers={'Authorization': 'Bearer ' + token, 'Accept': 'application/vnd.github+json'})
        with urllib.request.urlopen(request, timeout=15) as response:
            pr = json.load(response)
        require(pr['number'] == pull_request)
        event['selected_pull_request'] = pr
    return event


def select(site, benchmark, suite, event):
    require(suite in {'sample', 'full'} and benchmark in {'all', *TASKS})
    require(event == 'workflow_dispatch' or (suite == 'sample' and benchmark == 'all'))
    enabled = sorted(n for n, e in site.benchmarks.items() if e.enabled)
    require(enabled and set(enabled) <= set(TASKS))
    require(benchmark == 'all' or benchmark in enabled)
    chosen = enabled if benchmark == 'all' else [benchmark]
    site = site.model_copy(deep=True)
    for name, entry in site.benchmarks.items():
        entry.enabled = name in chosen
    require(site.inference.model_dump() == {'thinking': True, 'temperature': 0.0, 'max_tokens': 8192})
    require(all(site.benchmarks[n].inference is None for n in chosen))
    return site, enabled, chosen


def within(path, roots):
    path = Path(path)
    require(path.is_absolute())
    no_symlinks(path)
    require(any(path.resolve().is_relative_to(Path(root).resolve()) for root in roots))
    return path


def pin_changes(repo, pinned_sha, head_sha):
    require(isinstance(pinned_sha, str) and SHA.fullmatch(pinned_sha))
    result = subprocess.run(['git', '-C', str(repo), 'diff', '--name-only', pinned_sha, head_sha, '--', *TOOL_PATHS],
                            check=True, capture_output=True, text=True)
    return bool(result.stdout.strip())


# Remote command is fixed; only JSON on stdin contains operator-configured paths.
REMOTE = '''import json,os,sys
from pathlib import Path
from ama.deployment import CandidateConfig,deploy,status,stop
from ama.container_images import import_release
from ama.regression.inputs import no_symlinks
p=json.load(sys.stdin)
c=CandidateConfig.model_validate(p['config']); state=Path(p['state']); no_symlinks(state)
os.environ[c.token_env]=Path(p['token_file']).read_text().strip()
if p['action']=='deploy':
 state.parent.mkdir(mode=0o750,parents=True,exist_ok=False)
 (state.parent/'config.json').write_text(json.dumps(p['config']))
 (state.parent/'config.json').chmod(0o640)
 import_release(Path(c.release_manifest),c.release_sha256,c.platform)
 result=deploy(c,state)
elif p['action']=='status': result=status(c,state)
elif p['action']=='stop': result=stop(c,state)
else: raise ValueError('invalid action')
client=json.loads((state/'readiness.json').read_text())
print(json.dumps({'manifest':result,'client':client}))
'''


def remote(config, payload):
    require(Path(config['python']).is_absolute())
    command = [config['python'], '-c', REMOTE]
    transport = config.get('transport', 'ssh')
    if transport == 'ssh':
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.@-]*', config['ssh_host']) is not None)
        require(Path(config['ssh_config']).is_absolute())
        command = ['ssh', '-F', config['ssh_config'], '-o', 'BatchMode=yes',
                   '-o', 'StrictHostKeyChecking=yes', config['ssh_host'], shlex.join(command)]
    else:
        require(transport == 'local')
    result = subprocess.run(command,
                            input=json.dumps(payload), capture_output=True, text=True, check=True, timeout=600)
    return json.loads(result.stdout)


def prepare_candidate(operator, repo, head, build, release_sha, private):
    from ..deployment import CandidateConfig
    cfg = operator['tools']
    pinned = CandidateConfig.model_validate(read_json(Path(cfg['pinned_config'])))
    changed = pin_changes(repo, pinned.code_sha, head)
    if changed:
        name = 'ci-' + private.parent.name
        local = cfg.get('transport', 'ssh') == 'local'
        if local:
            # DGX 本机执行时，临时 release 和 state 留在本次 run，不写 NAS。
            published = (build / 'release.json').resolve()
            remote_release = published
            state = str(private / 'candidate' / 'state')
        else:
            root = within(operator['releases_directory'], [operator['nas_root']])
            publish_release(build/'release.json', release_sha, root, name)
            published = root/name/'release.json'
            remote_release = Path(cfg['remote_nas_root']) / published.relative_to(operator['nas_root'])
            state = str(Path(cfg['state_root'])/('candidate-' + name)/'state')
        values = pinned.model_dump(by_alias=True)
        values.update(candidate='candidate-' + name, code_sha=head, release_manifest=str(remote_release),
                      release_sha256=release_sha, host_port=cfg['candidate_port_base'] +
                          int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % cfg['candidate_port_count'])
        candidate = CandidateConfig.model_validate(values)
        action = 'deploy'
        tool_release = str(published)
    else:
        candidate, state, action = pinned, cfg['pinned_state'], 'status'
        tool_release = cfg['pinned_release_manifest']
        read_release(Path(tool_release), pinned.release_sha256, verify_archives=True, platform=pinned.platform)
    payload = {'action': action, 'config': candidate.model_dump(by_alias=True), 'state': state,
               'token_file': cfg['token_file']}
    write(private/'candidate-operation.json', {'changed': changed, 'payload': payload})
    result = remote(cfg, payload)
    require(result['manifest']['status'] == 'ready')
    require(result['manifest']['code_sha'] == candidate.code_sha)
    require(result['manifest']['release_sha256'] == candidate.release_sha256)
    # Readiness describes the service's container environment. Local credentials
    # must come from the trusted candidate config, never a remote-selected env name.
    client = {**result['client'], 'base_url': cfg['base_url'].format(port=candidate.host_port),
              'token_env': candidate.token_env}
    write(private/'candidate.json', result['manifest']); write(private/'tools.json', client)
    # 这里只含凭据的环境变量名，可供容器读取；凭据值另行传入。
    (private/'tools.json').chmod(0o444)
    write(private/'candidate-operation.json', {'changed': changed, 'payload': payload})
    write(private/'candidate-config.json', candidate.model_dump(by_alias=True))
    return {'remote_tools': str(private/'tools.json'), 'candidate_manifest': str(private/'candidate.json'),
            'tools_release_manifest': tool_release, 'tools_release_sha256': candidate.release_sha256}, payload if changed else None


def numeric(value):
    return type(value) in {int, float} and math.isfinite(value)


def public_report(report, context):
    """No arbitrary error string, path, model output, schema description, or ID passes."""
    result = {'schema': 'ama-ci-report-v1', 'ci': context,
              'suite': report.get('suite') if report.get('suite') in {'sample', 'full'} else 'sample',
              'status': report.get('status') if report.get('status') in {'passed', 'failed', 'incomplete'} else 'incomplete',
              'acceptance': 'passed' if report.get('acceptance') == 'passed' else 'not_passed', 'benchmarks': []}
    from .reporting import POLICY, SCORES, number
    result['reporting_policy'] = POLICY
    result['deployment_eligible'] = report.get('deployment_eligible') is True
    result['category'] = report.get('category') if report.get('category') in CATEGORIES else (
        'accepted' if result['status'] == 'passed' else next((r.get('category') for r in report.get('benchmarks', []) if r.get('status') != 'passed' and r.get('category') in CATEGORIES), 'ci_precondition_failed'))
    harness = report.get('harness', {})
    result['harness'] = {k: v for k, v in harness.items() if
        (k in {'source_git_sha', 'image_code_sha'} and isinstance(v, str) and SHA.fullmatch(v)) or
        (k == 'source_sha256' and isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v)) or
        (k == 'image_id' and isinstance(v, str) and re.fullmatch('sha256:[a-f0-9]{64}', v))}
    for key in ('release_sha256', 'acceptance_policy_sha256'):
        if re.fullmatch('[a-f0-9]{64}', str(report.get(key, ''))): result[key] = report[key]
    for row in report.get('benchmarks', []):
        if row.get('benchmark') not in context['selected_benchmarks']: continue
        item = {'benchmark': row['benchmark'],
                'status': row.get('status') if row.get('status') in {'passed', 'failed', 'blocked'} else 'failed',
                'category': row.get('category') if row.get('category') in CATEGORIES else 'preflight_failed'}
        item.update({k: row[k] for k in COUNTS if numeric(row.get(k))})
        item['deployment_eligible'] = row.get('deployment_eligible') is True
        item['clinical_scores'] = {}
        for key in sorted(SCORES):
            value = row.get('clinical_scores', {}).get(key)
            if number(value): item['clinical_scores'][key] = value
            elif isinstance(value, dict):
                item['clinical_scores'][key] = {k: value[k] for k in ('num', 'den', 'value') if number(value.get(k)) or value.get(k) is None}
        from .reporting import request_metrics
        perf_keys = request_metrics([], [], 0)['performance']
        item['performance'] = {k: v for k, v in row.get('performance', {}).items()
                               if k in perf_keys and (number(v) or v is None)}
        if 'tool_probe' in row:
            from ..remote_tools.probes import coverage_summary, validate_coverage
            try:
                validate_coverage(row['benchmark'], row['tool_probe'])
            except ValueError:
                item['tool_probe'] = {'status': 'failed'}
            else:
                item['tool_probe'] = coverage_summary(call_count=row['tool_probe']['call_count'],
                                                       session_count=row['tool_probe']['session_count'])
        for key, allowed in [('checks', CHECKS), ('contract_checks', CONTRACT_CHECKS)]:
            item[key] = {k: v for k, v in row.get(key, {}).items() if k in allowed and type(v) is bool}
        item['identity'] = {}
        for key, value in row.get('identity', {}).items():
            valid = ((key in HASH_KEYS or key == 'model_inventory_capability_evidence_sha256') and
                     (value is None or isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value)))
            valid = valid or (key == 'image_id' and isinstance(value, str) and re.fullmatch('sha256:[a-f0-9]{64}', value))
            valid = valid or (key == 'suite' and value in {'sample', 'full'})
            valid = valid or (key == 'benchmark' and value in TASKS)
            valid = valid or (key == 'scorer' and value in {REGISTRY[n].scorer for n in TASKS})
            valid = valid or (key in {'max_calls', 'request_timeout_seconds', 'concurrency', 'output_contract_version',
                                     'tool_probe_timeout_seconds'} and numeric(value))
            valid = valid or (key == 'recovery_policy' and value is None)
            valid = valid or (key == 'regression_config_version' and value == 'ama-regression-site-v1')
            valid = valid or (key == 'model_inventory_policy' and value == 'required')
            if valid: item['identity'][key] = value
        if re.fullmatch('[a-f0-9]{64}', str(row.get('fingerprint', ''))): item['fingerprint'] = row['fingerprint']
        stopping = row.get('stopping_category')
        item['stopping_category'] = stopping if stopping in {'cancelled', 'run_budget_exhausted', 'cancelled_or_budget'} else None
        item['checks']['no_explicit_stop'] = stopping is None and row.get('status') != 'cancelled'
        for key in ('inference_exit_code', 'scoring_exit_code', 'output_contract_version'):
            if type(row.get(key)) is int: item[key] = row[key]
        result['benchmarks'].append(item)
    return result


def publish_public(public, report):
    import xml.etree.ElementTree as ET
    public.mkdir(mode=0o700, exist_ok=True)
    write(public/'report.json', report)
    rows = report['benchmarks']
    suite = ET.Element('testsuite', name='AMA regression', tests=str(len(rows)),
                       failures=str(sum(r['status'] != 'passed' for r in rows)))
    for row in rows:
        case = ET.SubElement(suite, 'testcase', name=row['benchmark'])
        if row['status'] != 'passed': ET.SubElement(case, 'failure', message=row['category'])
    if not rows:
        suite.set('tests', '1'); suite.set('failures', '1')
        ET.SubElement(ET.SubElement(suite, 'testcase', name='preflight'), 'failure', message='ci_precondition_failed')
    elif (report['status'] != 'passed' or report['acceptance'] != 'passed') and suite.get('failures') == '0':
        suite.set('tests', str(len(rows) + 1)); suite.set('failures', '1')
        ET.SubElement(ET.SubElement(suite, 'testcase', name='coordinator'), 'failure', message=report['category'])
    ET.ElementTree(suite).write(public/'junit.xml', encoding='utf-8', xml_declaration=True)
    from .reporting import summary
    (public/'summary.md').write_text(summary(report))


@contextmanager
def cancellation():
    def interrupt(*_): raise KeyboardInterrupt
    old = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try: yield
    finally:
        for s, handler in old.items(): signal.signal(s, handler)


@contextmanager
def deadline(seconds):
    def interrupt(*_): raise KeyboardInterrupt
    old = signal.signal(signal.SIGALRM, interrupt)
    signal.alarm(seconds)
    try: yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def run(operator, context, repo, output, *, suite='sample', benchmark='all'):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = output/'private'; private.mkdir(mode=0o700)
    report = {'suite': suite, 'status': 'incomplete', 'acceptance': 'not_passed', 'benchmarks': []}
    candidate_cleanup = None
    # Capture Actions stdout before private log redirection. Publisher stops before
    # this command returns and the workflow writes the final Check Run outcome.
    with cancellation(), from_environment(output/'public', context.get('repository', '')) as progress, \
            (private/'coordinator.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
        try:
            site = Site.model_validate(read_json(Path(operator['site_config'])))
            site, enabled, chosen = select(site, benchmark, suite, context['event'])
            context.update(enabled_benchmarks=enabled, selected_benchmarks=chosen)
            require(site.nas_root == operator['nas_root'])
            site, base = bind_site(site, Path(operator['site_config']).parent, suite)
            inference_mounts, scoring_resources = [], []
            for name in chosen:
                scope = getattr(site.benchmarks[name], suite)
                for value, allowed in ((scope.inputs.directory, 'allowed_input_roots'),
                        (scope.inputs.artifact_root, 'allowed_artifact_roots'),
                        (scope.evaluation.directory, 'allowed_evaluation_roots'),
                        (scope.evaluation.targets_file, 'allowed_evaluation_roots'),
                        (scope.evaluation.rules_file, 'allowed_evaluation_roots'),
                        (scope.tool_data.resource_root if scope.tool_data else None, 'allowed_evaluation_roots')):
                    if value: within(base/value, operator[allowed])
                inference_mounts.extend(base/value for value in
                    (scope.inputs.directory, scope.inputs.artifact_root) if value)
                scoring_resources.extend(base/value for value in
                    (scope.evaluation.directory, scope.evaluation.targets_file, scope.evaluation.rules_file,
                     scope.tool_data.resource_root if scope.tool_data else None) if value)
            require(not any(resource.is_relative_to(mount) for resource in scoring_resources
                            for mount in inference_mounts))
            cfg = ExecutionConfig.model_validate(read_json(Path(operator['execution_config'])))
            require(cfg.model == 'dgx-qwen36' and cfg.thinking_adapter == 'qwen_chat_template')
            require(cfg.recovery is None and not cfg.resume_runs and cfg.model_inventory_policy == 'required')
            require(cfg.platform == 'linux/arm64')
            models_path = Path(cfg.model_config_file)
            require(models_path.is_absolute())
            model = read_json(models_path)['models'][cfg.model]
            require(model['base_url'].rstrip('/') == 'http://10.214.105.106:8000/v1' and model['model'] == 'qwen3.6')
            notify_progress(progress, 'build')
            export_context(repo, context['head_sha'], private/'context')
            build_images(private/'context', private/'build', [cfg.platform])
            release = private/'build'/'release.json'; release_sha = digest(release)
            cfg.release_manifest, cfg.release_sha256 = str(release), release_sha
            cfg.source_directory = str(private/'context'/'src'); cfg.concurrency = 4
            for name in chosen:
                budget = cfg.budgets[suite][name]
                budget.request_timeout_seconds = SAMPLE_REQUEST_TIMEOUT_SECONDS if suite == 'sample' else 300
                if suite == 'sample':
                    budget.max_run_seconds = SECONDS[name]
                    require(budget.max_calls_per_turn == (24 if name == 'mimic-cdm' else 1))
            if 'mimic-cdm' in chosen:
                notify_progress(progress, 'candidate', benchmark='mimic-cdm')
                tools, candidate_cleanup = prepare_candidate(operator, repo, context['head_sha'], private/'build', release_sha, private)
                for key, value in tools.items(): setattr(cfg, key, value)
            write(private/'site.json', site.model_dump(by_alias=True)); write(private/'execution.json', cfg.model_dump(by_alias=True))
            expected_source = source_identity(Path(cfg.source_directory))['sha256']
            suite_seconds = SAMPLE_SUITE_SECONDS if suite == 'sample' else int(operator['full_suite_seconds'])
            require(0 < suite_seconds <= 255600)
            with deadline(suite_seconds):
                report = execute_suite(private/'site.json', private/'execution.json', output/'regression', suite=suite, progress=progress)
            require(source_identity(Path(cfg.source_directory))['sha256'] == expected_source)
            require(report.get('harness', {}).get('source_sha256') == expected_source)
            report['harness']['source_git_sha'] = context['head_sha']
            report['ci'] = context
            write(output/'regression'/'report.json', report)
        except KeyboardInterrupt:
            report.update(status='incomplete', acceptance='not_passed', category='cancelled')
        except Exception:
            import traceback
            traceback.print_exc(file=log)
            report.update(status='incomplete', acceptance='not_passed', category='ci_precondition_failed')
        finally:
            notify_progress(progress, 'cleanup')
            if context['event'] != 'workflow_dispatch' and context.get('trigger_conclusion') != 'success':
                report.update(status='incomplete', acceptance='not_passed', category='source_ci_not_passed')
            operation = private/'candidate-operation.json'
            if candidate_cleanup is None and operation.exists():
                saved_operation = read_json(operation)
                if saved_operation.get('changed'): candidate_cleanup = saved_operation['payload']
            keep_candidate = (context['event'] == 'push' and context.get('trigger_conclusion') == 'success' and suite == 'sample'
                and context.get('selected_benchmarks') == context.get('enabled_benchmarks')
                and report.get('status') == 'passed' and report.get('acceptance') == 'passed'
                and report.get('deployment_eligible') is True
                and (private/'candidate.json').is_file())
            if candidate_cleanup is not None and not keep_candidate:
                try:
                    candidate_cleanup['action'] = 'stop'
                    remote(operator['tools'], candidate_cleanup)
                except Exception:
                    report.update(status='incomplete', acceptance='not_passed', category='candidate_cleanup_failed')
            context.setdefault('selected_benchmarks', list(TASKS))
            sanitized = public_report(report, context)
            from .reporting import attach_previous
            attach_previous(sanitized, output.parent)
            publish_public(output/'public', sanitized)
            if (output/'regression'/'report.json').exists():
                write(output/'regression'/'report.json', report)
            if keep_candidate:
                receipt = {**context, 'schema': 'ama-main-acceptance-v1',
                    'report_sha256': digest(output/'public'/'report.json'),
                    'site_config_sha256': digest(Path(operator['site_config'])),
                    'candidate_manifest_sha256': candidate_identity_sha256(read_json(private/'candidate.json')),
                    'candidate_name': read_json(private/'candidate.json')['candidate'],
                    'source_sha256': report['harness']['source_sha256']}
                for name in ('run_id', 'run_attempt', 'trigger_run_id', 'trigger_run_attempt'):
                    receipt[name] = int(context[name])
                accepted = output/'acceptance'; accepted.mkdir(mode=0o700)
                shutil.copyfile(output/'public'/'report.json', accepted/'report.json')
                write(accepted/'acceptance.json', receipt)
            notify_progress(progress, 'finished')
            write(output/'finished.json', {'finished_at': time.time(), 'candidate_retained': bool(candidate_cleanup and keep_candidate)})
    return 0 if sanitized['status'] == 'passed' and sanitized['acceptance'] == 'passed' else 2


def retain_30_days(root, *, now=None):
    """Only remove our completed run directories, never active or retained candidates."""
    now = time.time() if now is None else now
    root = Path(root)
    no_symlinks(root)
    if not root.exists(): return
    for path in root.iterdir():
        if path.is_symlink() or not path.is_dir() or not re.fullmatch(r'[0-9]+-[0-9]+', path.name): continue
        marker = path/'finished.json'
        if not marker.is_file() or marker.is_symlink(): continue
        record = read_json(marker)
        # Candidate operators archive/stop retained environments separately before
        # clearing this flag; never delete their only deployment identity.
        finished = record.get('finished_at')
        if numeric(finished) and finished < now - 30 * 86400:
            if record.get('candidate_retained'):
                # Preserve release/config identity needed by the deployment owner,
                # but never keep detailed clinical logs beyond retention.
                if (path/'regression').exists(): shutil.rmtree(path/'regression')
                (path/'private'/'coordinator.log').unlink(missing_ok=True)
            else:
                shutil.rmtree(path)


def trusted_config(path):
    path = Path(path)
    require(path.is_absolute() and any(path.is_relative_to(root) for root in ('/etc/ama', '/usr/local/etc/ama')))
    no_symlinks(path)
    for entry in (path, *path.parents):
        st = entry.stat()
        require(st.st_uid == 0 and st.st_mode & 0o022 == 0)
    return path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--operator', type=Path, required=True); p.add_argument('--event', type=Path, required=True)
    p.add_argument('--event-name', required=True); p.add_argument('--run-id', required=True); p.add_argument('--run-attempt', required=True)
    p.add_argument('--repo', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--suite', default='sample'); p.add_argument('--benchmark', default='all'); p.add_argument('--dispatch-sha')
    p.add_argument('--pull-request', type=int, default=0)
    args = p.parse_args(argv)
    try:
        event = read_json(args.event)
        if args.event_name == 'workflow_dispatch':
            event = dispatch_target(event, args.dispatch_sha, args.pull_request)
        else:
            require(args.pull_request == 0)
        context = identity(args.event_name, event, run_id=args.run_id, run_attempt=args.run_attempt)
        trusted_config(args.operator)
        operator = read_json(args.operator)
        for name in ('site_config', 'execution_config'):
            trusted_config(operator[name])
        trusted_config(operator['tools']['pinned_config'])
        if operator['tools'].get('transport', 'ssh') == 'ssh':
            trusted_config(operator['tools']['ssh_config'])
        execution = read_json(Path(operator['execution_config']))
        trusted_config(execution['model_config_file'])
        require(operator.get('schema') == 'ama-ci-operator-v1')
        require(Path(operator['output_root']).is_absolute())
        require(args.operator.is_absolute() and not str(args.operator).startswith(('/tmp/', '/private/tmp/')))
        within(args.output, [operator['output_root']])
        require(args.output.parent == Path(operator['output_root']))
        require(args.output.name == args.run_id + '-' + args.run_attempt)
        retain_30_days(operator['output_root'])
        return run(operator, context, args.repo, args.output, suite=args.suite, benchmark=args.benchmark)
    except (Exception, KeyboardInterrupt):
        print('AMA regression: precondition failed; private operator diagnostics required.')
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
