"""Small operator-only shared tools promotion, with exact rollback and no model CD."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from urllib.parse import quote
from uuid import uuid4
import zipfile

from pydantic import Field, model_validator

from . import deployment as d
from .container_images import _sha, _write, read_release, inspect_image
from .regression.config import Site
from .regression.inputs import canonical, no_symlinks
from .remote_tools.protocol import PROTOCOL, RemoteError, Strict


class SharedConfig(Strict):
    schema_name: str = Field(alias='schema', pattern='^ama-tools-shared-v1$')
    name: str = Field(pattern=r'^shared-[a-z0-9][a-z0-9-]{0,24}$')
    bind_host: str = '127.0.0.1'
    host_port: int = Field(ge=18000, le=65535)
    token_env: str = Field(pattern=r'^[A-Za-z_][A-Za-z0-9_]*$')
    site_config_file: str
    github_repository: str = Field(pattern=r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$')
    github_token_env: str = Field(pattern=r'^[A-Za-z_][A-Za-z0-9_]*$')
    workflow_path: str = '.github/workflows/regression.yml'
    trigger_workflow_path: str = '.github/workflows/ci.yml'
    artifact_name: str = 'ama-main-acceptance'
    candidates_directory: str | None = None
    drain_timeout_seconds: float = Field(default=120, gt=0, le=1800)

    @model_validator(mode='after')
    def paths(self):
        d.ipaddress.ip_address(self.bind_host)
        if not Path(self.site_config_file).is_absolute():
            raise ValueError('absolute_operator_site_required')
        if self.candidates_directory and not Path(self.candidates_directory).is_absolute():
            raise ValueError('absolute_candidates_directory_required')
        return self


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class GitHubEvidence:
    """Verify GitHub-hosted completed-run evidence using a separate operator key."""
    def __init__(self, config):
        self.config = config
        self.token = os.environ.get(config.github_token_env)
        if not self.token:
            raise RemoteError('github_operator_token_missing')
        self.base = 'https://api.github.com/repos/' + config.github_repository

    def _request(self, url, *, token=True):
        headers = {'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}
        if token:
            headers['Authorization'] = 'Bearer ' + self.token
        return urllib.request.Request(url, headers=headers)

    def json(self, path):
        try:
            with urllib.request.urlopen(self._request(self.base + path), timeout=20) as response:
                return json.load(response)
        except (OSError, ValueError):
            raise RemoteError('github_evidence_unavailable') from None

    def archive(self, artifact_id):
        # Never forward the GitHub operator token to the signed storage URL.
        opener = urllib.request.build_opener(_NoRedirect())
        try:
            response = opener.open(self._request(self.base + '/actions/artifacts/' + str(artifact_id) + '/zip'), timeout=20)
        except urllib.error.HTTPError as exc:
            if exc.code != 302 or not exc.headers.get('Location', '').startswith('https://'):
                raise RemoteError('github_artifact_unavailable') from None
            response = urllib.request.urlopen(self._request(exc.headers['Location'], token=False), timeout=30)
        with response:
            content = response.read(8 * 1024 * 1024 + 1)
        if len(content) > 8 * 1024 * 1024:
            raise RemoteError('github_artifact_limit')
        return content

    def verify(self, receipt_bytes, report_bytes):
        receipt = json.loads(receipt_bytes)
        main = self.json('/git/ref/heads/main')['object']['sha']
        run_id, attempt = receipt.get('run_id'), receipt.get('run_attempt')
        if type(run_id) is not int or type(attempt) is not int:
            raise RemoteError('github_run_identity_missing')
        run = self.json('/actions/runs/' + str(run_id))
        self._run(run, main, attempt, self.config.workflow_path, 'workflow_run')
        trigger_id, trigger_attempt = receipt.get('trigger_run_id'), receipt.get('trigger_run_attempt')
        if type(trigger_id) is not int or type(trigger_attempt) is not int:
            raise RemoteError('github_trigger_identity_missing')
        trigger = self.json('/actions/runs/' + str(trigger_id))
        self._run(trigger, main, trigger_attempt, self.config.trigger_workflow_path, 'push')
        if receipt.get('head_sha') != main:
            raise RemoteError('stale_main_acceptance')
        files = self.artifact_files(run_id)
        if files['acceptance.json'] != receipt_bytes or files['report.json'] != report_bytes:
            raise RemoteError('github_artifact_contents_mismatch')
        return main

    def artifact_files(self, run_id):
        artifacts = self.json('/actions/runs/' + str(run_id) + '/artifacts?per_page=100')
        matching = [a for a in artifacts.get('artifacts', []) if a.get('name') == self.config.artifact_name]
        if len(matching) != 1 or matching[0].get('expired'):
            raise RemoteError('github_acceptance_artifact_missing')
        artifact = matching[0]
        content = self.archive(artifact['id'])
        if artifact.get('digest') != 'sha256:' + _sha(content):
            raise RemoteError('github_artifact_digest_mismatch')
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = archive.namelist()
                if sorted(names) != ['acceptance.json', 'report.json'] or any(i.file_size > 4 * 1024 * 1024 for i in archive.infolist()):
                    raise RemoteError('github_artifact_contents_invalid')
                return {name: archive.read(name) for name in names}
        except zipfile.BadZipFile:
            raise RemoteError('github_artifact_contents_invalid') from None

    @staticmethod
    def _run(run, main, attempt, path, event):
        if (run.get('status') != 'completed' or run.get('conclusion') != 'success'
                or run.get('head_branch') != 'main' or run.get('head_sha') != main
                or run.get('event') != event or run.get('run_attempt') != attempt
                or run.get('path', '').split('@')[0] != path):
            raise RemoteError('github_run_not_current_main_success')


def validate_acceptance(config, receipt_bytes, report_bytes, candidate, candidate_manifest, *, current_main):
    """Reject partial/mixed/PR claims before any shared environment mutation."""
    receipt, report = json.loads(receipt_bytes), json.loads(report_bytes)
    site_path = Path(config.site_config_file)
    no_symlinks(site_path)
    site_bytes = site_path.read_bytes()
    site = Site.model_validate_json(site_bytes)
    enabled = sorted(name for name, entry in site.benchmarks.items() if entry.enabled)
    if (receipt.get('schema') != 'ama-main-acceptance-v1' or receipt.get('event') != 'push'
            or receipt.get('ref') != 'refs/heads/main' or receipt.get('head_sha') != current_main
            or receipt.get('report_sha256') != _sha(report_bytes)
            or receipt.get('site_config_sha256') != _sha(site_bytes)
            or receipt.get('candidate_name') != candidate.candidate
            or receipt.get('enabled_benchmarks') != enabled or not enabled):
        raise RemoteError('acceptance_receipt_invalid')
    if (report.get('schema') not in {'ama-regression-acceptance-v1', 'ama-ci-report-v1'} or report.get('suite') != 'sample'
            or report.get('status') != 'passed' or report.get('acceptance') != 'passed'
            or report.get('assessment') or report.get('category') in {'cancelled', 'cancelled_or_budget'}):
        raise RemoteError('acceptance_not_complete')
    harness = report.get('harness', {})
    if (harness.get('source_git_sha') != current_main
            or receipt.get('source_sha256') != harness.get('source_sha256')
            or not harness.get('source_sha256')):
        raise RemoteError('harness_main_identity_mismatch')
    rows = report.get('benchmarks', [])
    if sorted(r.get('benchmark', '') for r in rows) != enabled:
        raise RemoteError('acceptance_scope_incomplete')
    candidate_hash = d.candidate_identity_sha256(candidate_manifest)
    if (receipt.get('candidate_manifest_sha256') != candidate_hash
            or candidate_manifest.get('status') != 'ready'
            or candidate_manifest.get('protocol') != PROTOCOL
            or candidate_manifest.get('code_sha') != candidate.code_sha
            or candidate_manifest.get('release_sha256') != candidate.release_sha256):
        raise RemoteError('candidate_acceptance_identity_mismatch')
    release = read_release(candidate.release_manifest, candidate.release_sha256,
                           verify_archives=True, platform=candidate.platform)
    image = next(i for i in release.images if i.role == 'tools' and i.platform == candidate.platform)
    if (release.code_sha != candidate.code_sha
            or candidate_manifest.get('images', {}).get('tools', {}).get('image_id') != image.image_id):
        raise RemoteError('candidate_image_identity_mismatch')
    from .regression.config import REGISTRY
    tools_rows = []
    for row in rows:
        identity, checks, contract = row.get('identity', {}), row.get('checks', {}), row.get('contract_checks', {})
        required = {'cohort_complete', 'execution_completed', 'all_turns_processed', 'tools_and_cleanup_ok',
                    'model_transport_ok', 'model_call_accounting', 'calls_within_limit', 'scoring_completed',
                    'inference_exit_valid', 'no_explicit_stop'}
        if (row.get('status') != 'passed' or row.get('category') != 'accepted'
                or not required.issubset(checks) or not all(v is True for v in checks.values())
                or any(contract.get(k) is not True for k in ('all_decisions_present', 'citations_valid', 'summaries_present'))
                or row.get('stopping_category') is not None or row.get('http_429', 0)
                or row.get('scoring_exit_code') != 0 or row.get('inference_exit_code') not in {0, 1}
                or identity.get('source_sha256') != harness['source_sha256']
                or canonical(identity) != row.get('fingerprint')
                or identity.get('suite') != 'sample' or identity.get('benchmark') != row['benchmark']
                or identity.get('recovery_policy') is not None
                or row.get('assessment_identity') or row.get('reassessment_status')):
            raise RemoteError('acceptance_task_invalid')
        if (row.get('expected_episodes') != REGISTRY[row['benchmark']].sample_count
                or not isinstance(row.get('expected_turns'), int) or row['expected_turns'] < row['expected_episodes']
                or row.get('observed_turns') != row['expected_turns']
                or row.get('completed_turns') != row['expected_turns']):
            raise RemoteError('acceptance_coverage_incomplete')
        if REGISTRY[row['benchmark']].tools:
            from .remote_tools.probes import PROBE_POLICY_SHA256, validate_coverage
            validate_coverage(row['benchmark'], row.get('tool_probe'))
            if identity.get('tool_probe_policy_sha256') != PROBE_POLICY_SHA256:
                raise RemoteError('tool_probe_coverage_incomplete')
            tools_rows.append(row)
            if (identity.get('candidate_manifest_sha256') != candidate_hash
                    or identity.get('tools_release_sha256', identity.get('release_sha256')) != candidate.release_sha256
                    or identity.get('input_lock_sha256') != candidate_manifest.get('data', {}).get('input_lock_sha256')):
                raise RemoteError('accepted_tools_identity_mismatch')
    if not tools_rows:
        raise RemoteError('tools_not_accepted')
    # Bind current registration bytes and all service identity fields as well.
    data = d.RegisteredData(candidate.data_directory, candidate.registration_sha256)
    if (candidate_manifest.get('data') != data.identity().model_dump()
            or candidate_manifest.get('tool_schema_sha256') != data.registration.tool_schema_sha256):
        raise RemoteError('accepted_data_identity_mismatch')
    return {'main_sha': current_main, 'report_sha256': _sha(report_bytes), 'candidate_manifest_sha256': candidate_hash,
            'tools_image_id': image.image_id, 'tools_release_sha256': candidate.release_sha256,
            'protocol': PROTOCOL, 'data': candidate_manifest['data'],
            'tool_schema_sha256': candidate_manifest['tool_schema_sha256']}


@contextmanager
def _lock(state):
    no_symlinks(state)
    if not state.is_absolute():
        raise RemoteError('absolute_private_state_required')
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    if state.stat().st_uid != os.getuid() or state.stat().st_mode & 0o077:
        raise RemoteError('private_operator_state_required')
    no_symlinks(state / 'operation.lock')
    with (state / 'operation.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RemoteError('shared_operation_busy') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _read_pointer(state, name):
    path = state / (name + '.json')
    no_symlinks(path)
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    directory = Path(value['directory'])
    no_symlinks(directory)
    if directory.parent != state / 'versions':
        raise RemoteError('shared_state_identity_mismatch')
    config = d.CandidateConfig.model_validate(value['config'])
    d._owned(config, directory)
    return value


def _current_config(value):
    return d.CandidateConfig.model_validate(value['config'])


def _check_endpoint(config, value, state):
    old = _current_config(value)
    if (old.candidate != 'candidate-' + config.name or old.bind_host != config.bind_host
            or old.host_port != config.host_port or old.token_env != config.token_env
            or old.control_directory != str(state / 'control')):
        raise RemoteError('shared_endpoint_changed')
    return old


def _drain(config, state, current, nonce):
    if current is None:
        return
    old = _check_endpoint(config, current, state)
    if not old.control_directory:
        raise RemoteError('shared_drain_unsupported')
    d.status(old, Path(current['directory']))
    deadline = time.monotonic() + config.drain_timeout_seconds
    while True:
        status_file = state / 'control/status.json'
        no_symlinks(status_file)
        try:
            value = json.loads(status_file.read_text())
        except (OSError, ValueError):
            value = {}
        if (value.get('schema') == 'ama-tools-control-v1' and value.get('maintenance') == nonce
                and value.get('active_sessions') == 0 and value.get('closed') is False
                and value.get('cleanup_failures') == 0):
            return
        if time.monotonic() >= deadline:
            raise RemoteError('shared_sessions_not_drained')
        time.sleep(min(.2, max(0, deadline - time.monotonic())))


def _restore(value):
    config, directory = _current_config(value), Path(value['directory'])
    d._owned(config, directory)
    _, _, client = d.plan(config, directory)
    release = read_release(config.release_manifest, config.release_sha256, verify_archives=True, platform=config.platform)
    for item in release.images:
        if item.role == 'tools' and item.platform == config.platform:
            inspect_image(item, release)
    d._compose(directory, 'up', '-d', '--no-build', '--pull', 'never', env=d._environment(config))
    d._ready(config, directory, client, wait=True)


def _check_drain_image(image_id):
    # Old images lack this optional operator control capability. Detect that
    # before stopping a live shared service, without mounting data or secrets.
    try:
        d._run(['docker', 'run', '--rm', '--network', 'none', '--read-only',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges:true',
            '--entrypoint', 'python', image_id, '-c',
            'import inspect; from ama.remote_tools.cli import ServeConfig; '
            'from ama.remote_tools.service import ToolService; '
            'assert "control_directory" in ServeConfig.model_fields; '
            'assert "control_directory" in inspect.signature(ToolService).parameters'], timeout=30)
    except (OSError, ValueError):
        raise RemoteError('shared_drain_unsupported') from None


def _record(state, value):
    _write(state / 'last-operation.json', {**value, 'at': datetime.now(timezone.utc).isoformat()})


def _client_descriptor(config, value):
    directory = Path(value['directory'])
    candidate = _check_endpoint(config, value, directory.parent.parent)
    _, _, client = d.plan(candidate, directory)
    host = config.bind_host
    if host == '0.0.0.0':
        host = '127.0.0.1'
    elif host == '::':
        host = '::1'
    if ':' in host:
        host = '[' + host + ']'
    return client.model_copy(update={'base_url': f'http://{host}:{config.host_port}',
                                    'token_env': config.token_env}).model_dump(by_alias=True)


def _change(config, state, current, target, *, deploy_new, before_switch=None):
    control = state / 'control'
    no_symlinks(control)
    control.mkdir(mode=0o777, exist_ok=True)
    control.chmod(0o777)  # Only this narrow mount is writable by container UID 10001.
    nonce = uuid4().hex
    switched = False
    previous_path = state / 'previous.json'
    no_symlinks(previous_path)
    previous_value = json.loads(previous_path.read_text()) if previous_path.exists() else None
    client_path = state / 'client.json'
    no_symlinks(client_path)
    target_client = _client_descriptor(config, target)
    try:
        _write(control / 'maintenance.json', {'nonce': nonce})
        (control / 'maintenance.json').chmod(0o444)
        _drain(config, state, current, nonce)
        if before_switch is not None:
            before_switch()
        _record(state, {'status': 'switching', 'target_identity': target['identity']})
        switched = True
        if current:
            d.stop(_current_config(current), Path(current['directory']))
        if deploy_new:
            d.deploy(_current_config(target), Path(target['directory']))
        else:
            _restore(target)
        if current:
            _write(state / 'previous.json', current)
        _write(state / 'current.json', target)
        _write(client_path, target_client)
        control.joinpath('maintenance.json').unlink()
        result = {'status': 'promoted' if deploy_new else 'rolled_back', 'identity': target['identity']}
        _record(state, result)
        return result
    except BaseException:
        restored = False
        if switched:
            try:
                directory = Path(target['directory'])
                if (directory / 'manifest.json').exists():
                    d.stop(_current_config(target), directory)
                if current:
                    _restore(current)
                    _write(state / 'current.json', current)
                    _write(client_path, _client_descriptor(config, current))
                    restored = True
                else:
                    (state / 'current.json').unlink(missing_ok=True)
                    client_path.unlink(missing_ok=True)
                if previous_value is not None:
                    _write(previous_path, previous_value)
                else:
                    previous_path.unlink(missing_ok=True)
            except BaseException:
                _record(state, {'status': 'failed', 'category': 'shared_rollback_failed', 'maintenance': True})
                raise RemoteError('shared_rollback_failed') from None
        if not switched or restored:
            control.joinpath('maintenance.json').unlink(missing_ok=True)
        _record(state, {'status': 'failed', 'category': 'shared_change_failed', 'restored_previous': restored})
        raise


def promote(config, state, *, receipt_path, report_path, candidate_config_path, candidate_state):
    state = Path(state).absolute()
    for path in (receipt_path, report_path, candidate_config_path, candidate_state):
        no_symlinks(Path(path))
    receipt_bytes, report_bytes = Path(receipt_path).read_bytes(), Path(report_path).read_bytes()
    candidate = d.CandidateConfig.model_validate_json(Path(candidate_config_path).read_bytes())
    manifest = d._owned(candidate, Path(candidate_state))
    evidence = GitHubEvidence(config)
    current_main = evidence.verify(receipt_bytes, report_bytes)
    # A historical acceptance never substitutes for current registration/container health.
    d.status(candidate, Path(candidate_state))
    identity = validate_acceptance(config, receipt_bytes, report_bytes, candidate, manifest, current_main=current_main)
    with _lock(state):
        current = _read_pointer(state, 'current')
        # No reuse of candidate port/name; this is one dedicated stable tools endpoint.
        control = state / 'control'
        control.mkdir(mode=0o777, exist_ok=True)
        control.chmod(0o777)
        deployed = candidate.model_copy(update={'candidate': 'candidate-' + config.name,
            'bind_host': config.bind_host, 'host_port': config.host_port, 'token_env': config.token_env,
            'control_directory': str(control)})
        if current:
            old = _check_endpoint(config, current, state)
            runtime_keys = {'tools_image_id', 'tools_release_sha256', 'protocol', 'data', 'tool_schema_sha256'}
            if (all(current['identity'].get(k) == identity[k] for k in runtime_keys)
                    and d._fingerprint(old) == d._fingerprint(deployed)):
                if (control / 'maintenance.json').exists():
                    raise RemoteError('shared_maintenance_pending')
                d.status(old, Path(current['directory']))
                _write(state / 'client.json', _client_descriptor(config, current))
                return {'status': 'unchanged', 'identity': identity}
        directory = state / 'versions' / uuid4().hex
        d.plan(deployed, directory)
        d._environment(deployed)
        release = read_release(deployed.release_manifest, deployed.release_sha256,
                               verify_archives=True, platform=deployed.platform)
        for item in release.images:
            if item.role == 'tools' and item.platform == deployed.platform:
                inspect_image(item, release)
                _check_drain_image(item.image_id)
        target = {'directory': str(directory), 'config': deployed.model_dump(by_alias=True), 'identity': identity}
        def still_current():
            if evidence.json('/git/ref/heads/main').get('object', {}).get('sha') != current_main:
                raise RemoteError('stale_main_acceptance')
        return _change(config, state, current, target, deploy_new=True, before_switch=still_current)


def rollback(config, state):
    state = Path(state).absolute()
    with _lock(state):
        current, previous = _read_pointer(state, 'current'), _read_pointer(state, 'previous')
        if current is None or previous is None:
            raise RemoteError('shared_previous_missing')
        _check_endpoint(config, current, state)
        _check_endpoint(config, previous, state)
        return _change(config, state, current, previous, deploy_new=False)


def load_operator_config(path):
    """Shared CD never reads its authority from a PR checkout or writable home."""
    path = Path(path)
    def trusted(candidate):
        no_symlinks(candidate)
        if (not candidate.is_absolute() or Path('/etc/ama') not in candidate.parents
                or candidate.stat().st_uid != 0 or candidate.stat().st_mode & 0o022):
            raise RemoteError('root_owned_operator_config_required')
        for parent in candidate.parents:
            if parent == Path('/etc'):
                break
            if parent.stat().st_uid != 0 or parent.stat().st_mode & 0o022:
                raise RemoteError('root_owned_operator_config_required')
    trusted(path)
    config = SharedConfig.model_validate_json(path.read_bytes())
    site = Path(config.site_config_file)
    trusted(site)
    return config


def reconcile(config, state):
    """One independent Spark operator polling iteration; suitable for a timer."""
    if config.candidates_directory is None:
        raise RemoteError('candidates_directory_missing')
    evidence = GitHubEvidence(config)
    main = evidence.json('/git/ref/heads/main')['object']['sha']
    workflow = quote(config.workflow_path.rsplit('/', 1)[-1], safe='')
    runs = evidence.json('/actions/workflows/' + workflow + '/runs?branch=main&status=success&per_page=20')
    eligible = [run for run in runs.get('workflow_runs', [])
                if run.get('head_sha') == main and run.get('head_branch') == 'main'
                and run.get('event') == 'workflow_run' and run.get('status') == 'completed'
                and run.get('conclusion') == 'success'
                and run.get('path', '').split('@')[0] == config.workflow_path]
    if not eligible:
        return {'status': 'waiting', 'category': 'no_accepted_current_main', 'shared_promotion': 'not_run'}
    files = None
    for run in sorted(eligible, key=lambda item: (item['id'], item.get('run_attempt', 0)), reverse=True):
        try:
            files = evidence.artifact_files(run['id'])
            break
        except RemoteError as exc:
            if exc.category != 'github_acceptance_artifact_missing':
                raise
            # PR coordinators also run from main, but do not publish a main
            # acceptance artifact. They must not hide an accepted main run.
    if files is None:
        return {'status': 'waiting', 'category': 'no_accepted_current_main', 'shared_promotion': 'not_run'}
    receipt = json.loads(files['acceptance.json'])
    if receipt.get('run_id') != run['id'] or receipt.get('run_attempt') != run.get('run_attempt'):
        raise RemoteError('github_receipt_run_mismatch')
    name = receipt.get('candidate_name', '')
    if not isinstance(name, str) or not re.fullmatch(r'candidate-[a-z0-9][a-z0-9-]{0,39}', name):
        raise RemoteError('candidate_name_invalid')
    candidate_root = Path(config.candidates_directory) / name
    no_symlinks(candidate_root)
    candidate_config = candidate_root / 'config.json'
    no_symlinks(candidate_config)
    if d.CandidateConfig.model_validate_json(candidate_config.read_bytes()).candidate != name:
        raise RemoteError('candidate_name_mismatch')
    state = Path(state).absolute()
    # Evidence is retained privately. Shared change has its own exclusive lock.
    with _lock(state):
        directory = state / 'evidence' / (str(run['id']) + '-' + str(run['run_attempt']))
        no_symlinks(directory)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        for filename, content in files.items():
            path = directory / filename
            no_symlinks(path)
            if path.exists() and path.read_bytes() != content:
                raise RemoteError('github_evidence_changed')
            if not path.exists():
                with path.open('xb') as stream:
                    stream.write(content)
                path.chmod(0o600)
    return promote(config, state, receipt_path=directory / 'acceptance.json',
        report_path=directory / 'report.json', candidate_config_path=candidate_config,
        candidate_state=candidate_root / 'state')
