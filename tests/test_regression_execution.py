import json
from pathlib import Path
import threading
import time
import io
import shutil

import pytest

from ama.concurrent_run import execute_concurrent
from ama.model import ModelError
from ama.regression.execution import (ExecutionConfig, assess_run, compare, container_command,
                                      classify_scored_run, numeric_summary, project_targets, write_reports)
from ama.regression.inputs import InputLock
from fakes import FakeModel
from test_cli import dataset
from test_remote_tools import environment
from test_regression import bundle


def answer(turn):
    return json.dumps({'turn_id': turn, 'answer': None, 'citations': [], 'reasoning_summary': 'Insufficient evidence.'})


def test_workers_overlap_bound_isolation_and_standard_eval_shape(tmp_path):
    root = dataset(tmp_path, two=True)
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    counters = {'active': 0, 'peak': 0}
    models = []

    class Worker(FakeModel):
        def complete(self, history, tools=None):
            with lock:
                counters['active'] += 1
                counters['peak'] = max(counters['peak'], counters['active'])
            try:
                barrier.wait(timeout=3)
                time.sleep(.01)
                return super().complete(history, tools)
            finally:
                with lock:
                    counters['active'] -= 1

    def factory():
        model = Worker(answer('t1'), answer('t2'))
        models.append(model)
        return model

    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs', model_factory=factory)
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert counters['peak'] == 2
    assert len(models) == 2 and models[0] is not models[1]
    assert all(len(model.requests[0][0]) == 2 and len(model.requests[1][0]) == 4 for model in models)
    assert manifest['termination'] == 'completed'
    assert len(manifest['child_runs']) == 2
    assert len(rows) == 4 and {r['episode_id'] for r in rows} == {'ep', 'other'}
    from ama.cli import _eval_run
    assert _eval_run(run) == 0


def test_worker_failure_is_not_hidden_and_calls_persist(tmp_path):
    root = dataset(tmp_path, two=True)
    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(ModelError('failed request')))
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    events = [json.loads(x) for x in (run / 'diagnostics.jsonl').read_text().splitlines()]
    assert manifest['termination'] == 'completed_with_errors'
    assert len(rows) == 4
    assert sum(r['model_calls'] for r in rows) == 2
    assert sum(e['kind'] == 'model_call' for e in events) == 2
    assert all(r['decision'] is None for r in rows)


def test_first_429_stops_scheduling_without_retrying_or_losing_denominator(tmp_path):
    root = dataset(tmp_path, two=True)
    created = []
    def factory():
        created.append(1)
        return FakeModel(ModelError('rate limited', http_status=429))
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs', model_factory=factory)
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    events = [json.loads(x) for x in (run / 'diagnostics.jsonl').read_text().splitlines()]
    assert len(created) == 1
    assert manifest['termination'] == 'rate_limited' and manifest['stopping_category'] == 'provider_rate_limited'
    assert len(rows) == 4 and sum(r['model_calls'] for r in rows) == 1
    assert sum(e['kind'] == 'model_call' for e in events) == 1
    assert all(r['error'] == 'provider_rate_limited' for r in rows if r['episode_id'] == 'other')
    lock = InputLock.model_validate({'schema': 'ama-regression-input-v1', 'benchmark': 'rocov2',
        'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'source_lock_sha256': '0' * 64,
        'episode_ids': manifest['episode_ids'], 'expected_turns': manifest['expected_turns'],
        'files': {}, 'artifact_files': {}})
    diagnostics = assess_run(run, lock)['output_diagnostics']
    assert diagnostics['unrecoverable_decisions'] == 0
    assert diagnostics['model_error_turns'] == 1 and diagnostics['not_executed_turns'] == 3


def test_worker_limit_applies_across_multiple_batches_and_dataset_loaded_once(tmp_path, monkeypatch):
    from test_data import example, write_dataset
    root = tmp_path / 'data'; root.mkdir()
    episodes = [{**example(), 'id': str(i)} for i in range(6)]
    write_dataset(root, episodes)
    (root / 'instructions.txt').write_text('Synthetic test.')
    lock = threading.Lock(); state = {'active': 0, 'peak': 0, 'models': 0}

    class Slow(FakeModel):
        def complete(self, history, tools=None):
            with lock:
                state['active'] += 1; state['peak'] = max(state['peak'], state['active'])
            try:
                time.sleep(.01)
                return super().complete(history, tools)
            finally:
                with lock:
                    state['active'] -= 1

    def factory():
        with lock:
            state['models'] += 1
        return Slow(answer('t1'), answer('t2'))

    monkeypatch.setattr('ama.runner.load_dataset', lambda *a, **k: pytest.fail('worker reloaded full dataset'))
    run = execute_concurrent(root, FakeModel(), concurrency=2, runs_root=tmp_path / 'runs', model_factory=factory)
    assert state == {'active': 0, 'peak': 2, 'models': 6}
    assert len((run / 'workers.jsonl').read_text().splitlines()) == 6


def test_deadline_cleans_independent_real_http_tool_sessions(environment, tmp_path, monkeypatch):
    from ama.model import Model
    from ama.remote_tools.service import ToolsHTTPServer
    from fakes import calls, call
    root, _, service, direct = environment
    server = ToolsHTTPServer(('127.0.0.1', 0), service)
    thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
    thread.start()
    config = direct.config.model_copy(update={'base_url': f'http://127.0.0.1:{server.server_port}'})
    path = tmp_path / 'client.json'; path.write_text(json.dumps(config.model_dump(by_alias=True)))
    monkeypatch.setenv('TEST_MODEL_KEY', 'synthetic-key')
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test', 'api_key_env': 'TEST_MODEL_KEY'})

    def complete(self, history, tools=None):
        time.sleep(.25)
        return calls(call('read', '{}'))

    monkeypatch.setattr(Model, 'complete', complete)
    try:
        run = execute_concurrent(root, source, concurrency=2, max_run_seconds=.2,
                                 runs_root=tmp_path / 'runs', remote_tools=path)
        assert not service.sessions
        events = [json.loads(x) for x in (run / 'diagnostics.jsonl').read_text().splitlines()]
        cleanup = [e for e in events if e['kind'] == 'remote_cleanup']
        assert len(cleanup) == 2 and all(e['status'] == 'ok' for e in cleanup)
        sessions = [e['session_id'] for e in events if e['kind'] == 'remote_session']
        assert len(set(sessions)) == 2
        assert json.loads((run / 'manifest.json').read_text())['termination'] == 'interrupted'
    finally:
        server.shutdown(); server.server_close(); thread.join(timeout=2)


def test_deadline_prevents_new_model_calls_and_keeps_expected_rows(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import ama.concurrent_run as scheduler
    root = dataset(tmp_path, two=True)
    monkeypatch.setenv('TEST_MODEL_KEY', 'only-for-offline-tests')
    from ama.model import Model
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test', 'api_key_env': 'TEST_MODEL_KEY'})
    calls = []
    # Hold the scheduler clock before its deadline until the first admitted
    # request completes. Dataset/recorder setup time cannot consume this budget.
    now = [100.0]
    monkeypatch.setattr(scheduler, 'time', SimpleNamespace(monotonic=lambda: now[0]))

    def complete(self, history, tools=None):
        assert now[0] < self.deadline
        calls.append(1)
        now[0] = self.deadline + 1
        return {'role': 'assistant', 'content': answer('t1')}

    monkeypatch.setattr(Model, 'complete', complete)
    run = execute_concurrent(root, source, concurrency=1, max_run_seconds=1, runs_root=tmp_path / 'runs')
    manifest = json.loads((run / 'manifest.json').read_text())
    rows = [json.loads(x) for x in (run / 'decisions.jsonl').read_text().splitlines()]
    assert len(calls) == 1
    assert manifest['termination'] == 'interrupted'
    assert manifest['stopping_category'] == 'run_budget_exhausted'
    assert sum(r['termination'] == 'completed' for r in rows) == 1
    assert len(rows) == 4 and any(r['termination'] == 'not_executed' for r in rows)


def test_cancelled_followup_does_not_reuse_previous_token_usage(monkeypatch):
    from ama.concurrent_run import BudgetModel
    from ama.model import Model
    monkeypatch.setenv('TEST_MODEL_KEY', 'synthetic-key')
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test', 'api_key_env': 'TEST_MODEL_KEY'})
    cancelled = threading.Event(); cancelled.set()
    model = BudgetModel(source, cancelled, None)
    model.last_usage = {'total_tokens': 123}
    with pytest.raises(KeyboardInterrupt):
        model.complete([])
    assert model.last_usage is None


def test_isolated_container_mounts_and_scoring_network(tmp_path):
    kwargs = dict(image='sha256:' + 'a' * 64, platform='linux/arm64', name='test',
                  source=tmp_path / 'src', inputs=tmp_path / 'inputs', artifacts=tmp_path / 'artifacts', runs=tmp_path / 'runs')
    infer = container_command(**kwargs, model_file=tmp_path / 'model.json', key_env='TEST_KEY')
    assert not any('/targets.jsonl' in x or '/eval.json' in x for x in infer)
    assert 'TEST_KEY' in infer and '--read-only' in infer
    score = container_command(**kwargs, score_resources={'targets.jsonl': tmp_path / 'targets.jsonl', 'eval.json': tmp_path / 'eval.json'})
    assert score[score.index('--network') + 1] == 'none'
    assert 'TEST_KEY' not in score and not any('/config/ama.json' in x for x in score)


def test_recovered_output_and_strict_contract_are_separate_checks(tmp_path):
    root = dataset(tmp_path)
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs',
        model_factory=lambda: FakeModel('```json\n' + answer('t1') + '\n```', answer('t2')))
    manifest = json.loads((run / 'manifest.json').read_text())
    lock = InputLock.model_validate({'schema': 'ama-regression-input-v1', 'benchmark': 'rocov2',
        'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'source_lock_sha256': '0' * 64,
        'episode_ids': manifest['episode_ids'], 'expected_turns': manifest['expected_turns'],
        'files': {}, 'artifact_files': {}})
    result = assess_run(run, lock)
    assert result['output_checks']['all_decisions_present']
    assert result['checks']['execution_completed']
    assert result['output_checks']['citations_valid']  # valid abstention requires empty citations
    assert result['output_checks']['strict_output_compliance'] is False
    assert result['model_calls'] == 2
    assert result['output_diagnostics']['parser_recovered_decisions'] == 1
    result.update(benchmark='pathvqa', inference_exit_code=0, scoring_exit_code=0)
    classify_scored_run(result, {'valid_answer_rate': 0.0, 'binary_valid_choice_rate': 0.0})
    assert result['status'] == 'passed' and result['output_status'] == 'issues_reported'
    assert result['output_checks']['task_answer_valid'] is False


def test_model_transport_failure_still_fails_environment_after_reclassification(tmp_path):
    root = dataset(tmp_path)
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(ModelError('transport failed')))
    manifest = json.loads((run / 'manifest.json').read_text())
    lock = InputLock.model_validate({'schema': 'ama-regression-input-v1', 'benchmark': 'rocov2',
        'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'source_lock_sha256': '0' * 64,
        'episode_ids': manifest['episode_ids'], 'expected_turns': manifest['expected_turns'],
        'files': {}, 'artifact_files': {}})
    result = assess_run(run, lock)
    result.update(benchmark='rocov2', inference_exit_code=1, scoring_exit_code=0)
    classify_scored_run(result, {})
    assert result['checks']['model_transport_ok'] is False
    assert result['status'] == 'failed' and result['category'] == 'environment_failure'


@pytest.mark.parametrize('failure', ['unparseable', 'unreleased_citation', 'missing_citation'])
def test_true_decision_contract_failures_still_gate(tmp_path, failure):
    root = dataset(tmp_path)
    reply = 'unparseable output' if failure == 'unparseable' else json.dumps({
        'turn_id': 't1', 'answer': 'an answer',
        'citations': ['unreleased'] if failure == 'unreleased_citation' else [],
        'reasoning_summary': 'Synthetic summary.'})
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs',
                             model_factory=lambda: FakeModel(reply, answer('t2')))
    manifest = json.loads((run / 'manifest.json').read_text())
    lock = InputLock.model_validate({'schema': 'ama-regression-input-v1', 'benchmark': 'rocov2',
        'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'source_lock_sha256': '0' * 64,
        'episode_ids': manifest['episode_ids'], 'expected_turns': manifest['expected_turns'],
        'files': {}, 'artifact_files': {}})
    result = assess_run(run, lock)
    result.update(benchmark='rocov2', inference_exit_code=1 if failure == 'unparseable' else 0, scoring_exit_code=0)
    classify_scored_run(result, {})
    assert result['environment_status'] == 'passed'
    assert result['contract_status'] == 'failed'
    assert result['status'] == 'failed' and result['category'] == 'decision_contract_invalid'


def test_scoring_projects_only_locked_targets_from_full_source(tmp_path):
    from types import SimpleNamespace
    from ama.regression.inputs import canonical
    from ama.regression.config import RegressionError
    source = tmp_path / 'all-targets.jsonl'
    selected = {'id': 'selected', 'turns': {'t1': {'answer': 'reference'}}}
    other = {'id': 'unselected', 'turns': {'t1': {'answer': 'MUST_NOT_PROJECT'}}}
    source.write_text(json.dumps(other) + '\n' + json.dumps(selected) + '\n')
    scope = SimpleNamespace(evaluation=SimpleNamespace(targets_file=str(source)))
    lock = SimpleNamespace(episode_ids=['selected'])
    scoring = {'selected_targets_sha256': canonical([selected])}
    destination = tmp_path / 'selected.jsonl'
    project_targets(scope, lock, scoring, destination, base=tmp_path)
    assert [json.loads(x) for x in destination.read_text().splitlines()] == [selected]
    assert 'MUST_NOT_PROJECT' not in destination.read_text()
    with pytest.raises(RegressionError, match='selected_targets_identity_mismatch'):
        project_targets(scope, lock, {'selected_targets_sha256': '0' * 64}, tmp_path / 'wrong.jsonl', base=tmp_path)


def test_reports_keep_blockers_failing_and_sanitize_text(tmp_path):
    report = {'suite': 'sample', 'model': 'dgx-qwen36', 'status': 'incomplete',
              'benchmarks': [{'benchmark': 'mimic-cdm', 'status': 'blocked', 'category': 'scope_not_configured'}]}
    write_reports(tmp_path, report)
    assert 'failures="1"' in (tmp_path / 'junit.xml').read_text()
    assert 'incomplete' in (tmp_path / 'summary.md').read_text()
    assert numeric_summary({'score': .5, 'raw_text': 'private', 'nested': {'num': 3}}) == {'score': .5, 'nested': {'num': 3}}
    assert compare(report, report)['benchmarks'][0]['comparable'] is False


@pytest.mark.parametrize('cancel_run', [False, True])
def test_suite_reuses_standard_run_eval_and_keeps_missing_task_incomplete(bundle, tmp_path, monkeypatch, cancel_run):
    from ama.regression import execution as e
    from ama.regression.inputs import digest
    from ama.cli import _eval_run
    from test_deployment import make_release
    source, out, site = bundle
    site['benchmarks']['mimic-cdm'] = {'enabled': True, 'view': 'interactive'}
    if cancel_run:
        monkeypatch.setitem(e.REGISTRY, 'z-later', e.REGISTRY['rocov2'])
        site['benchmarks']['z-later'] = site['benchmarks']['rocov2']
    site_file = tmp_path / 'site.json'; site_file.write_text(json.dumps(site))
    release = make_release(tmp_path / 'release')
    model_file = tmp_path / 'models.json'
    model_file.write_text(json.dumps({'models': {'fixture': {'base_url': 'http://unused.invalid/v1',
        'model': 'fixture', 'api_key_env': 'NO_KEY_READ'}}}))
    monkeypatch.setenv('NO_KEY_READ', 'synthetic-key-never-published')
    runtime = {'schema': 'ama-regression-execution-v1', 'model': 'fixture',
        'model_config_file': str(model_file), 'release_manifest': str(release),
        'release_sha256': digest(release), 'platform': 'linux/arm64',
        'source_directory': str(Path(__file__).resolve().parents[1] / 'src'), 'concurrency': 2,
        'budgets': {'sample': {'rocov2': {'max_calls_per_turn': 2, 'request_timeout_seconds': 2.0,
                                        'max_run_seconds': 10.0, 'evidence': 'unmeasured'}}}}
    runtime_file = tmp_path / 'execution.json'; runtime_file.write_text(json.dumps(runtime))
    monkeypatch.setattr(e, 'inspect_image', lambda *a: {})
    monkeypatch.setattr(e.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'{"data":[{"id":"fixture"}]}'))
    view = tmp_path / 'container-view'; view.mkdir()
    observed = []

    def fake_container(command, private, name, timeout):
        mounts = {}
        for index, value in enumerate(command):
            if value == '--mount':
                parts = dict(x.split('=', 1) for x in command[index + 1].split(',') if '=' in x)
                mounts[parts['target']] = Path(parts['source'])
        observed.append(mounts)
        runs = mounts['/runs']
        if '--model' in command:
            assert '/dataset/targets.jsonl' not in mounts and '/dataset/eval.json' not in mounts
            if cancel_run:
                raise KeyboardInterrupt()
            for filename in ['dataset.json', 'episodes.jsonl', 'instructions.txt']:
                shutil.copyfile(mounts['/dataset/' + filename], view / filename)
            shutil.copytree(mounts['/dataset/artifacts'], view / 'artifacts')
            reply = '```json\n' + json.dumps({'turn_id': 't1', 'answer': {'caption': 'Synthetic prediction.'},
                                'citations': ['image'], 'reasoning_summary': 'Synthetic explanation.'}) + '\n```'
            def worker_model():
                model = FakeModel(reply)
                model.name = 'fixture'
                model.config = json.loads(model_file.read_text())['models']['fixture']
                return model
            execute_concurrent(view, worker_model(), concurrency=2, runs_root=runs,
                               model_factory=worker_model)
            return 0
        assert '--network' in command and command[command.index('--network') + 1] == 'none'
        for filename in ['targets.jsonl', 'eval.json']:
            shutil.copyfile(mounts['/dataset/' + filename], view / filename)
        return _eval_run(next(runs.glob('*/manifest.json')).parent)

    monkeypatch.setattr(e, 'run_container', fake_container)
    result = e.execute_suite(site_file, runtime_file, tmp_path / 'report')
    rows = {r['benchmark']: r for r in result['benchmarks']}
    assert rows['mimic-cdm']['status'] == 'blocked' and rows['mimic-cdm']['expected_episodes'] == 100
    assert result['acceptance'] == 'not_passed'
    if cancel_run:
        assert rows['rocov2']['status'] == 'cancelled'
        assert rows['z-later']['status'] == 'cancelled'
        assert result['status'] == 'cancelled' and len(observed) == 1
    else:
        assert rows['rocov2']['status'] == 'passed' and rows['rocov2']['model_calls'] == 2
        assert rows['rocov2']['output_status'] == 'issues_reported'
        assert rows['rocov2']['output_diagnostics']['parser_recovered_decisions'] == 2
        assert result['status'] == 'incomplete' and len(observed) == 2
        original_path = tmp_path / 'report' / 'report.json'
        original_bytes = original_path.read_bytes()
        def forbidden(*args, **kwargs):
            pytest.fail('post-hoc assessment must not call model, tools, containers or dotenv')
        monkeypatch.setattr(e.urllib.request, 'urlopen', forbidden)
        monkeypatch.setattr(e, 'run_container', forbidden)
        monkeypatch.setattr('ama.cli._load_dotenv', forbidden)
        from ama.cli import main
        assert main(['regression', 'assess', '--config', str(site_file), '--report', str(original_path),
                     '--output', str(tmp_path / 'reassessed')]) == 2
        reassessed = json.loads((tmp_path / 'reassessed/report.json').read_text())
        assert reassessed['assessment']['model_calls_added'] == 0
        assert reassessed['assessment']['source_report_sha256'] == digest(original_path)
        assert original_path.read_bytes() == original_bytes
        assert next(r for r in reassessed['benchmarks'] if r['benchmark'] == 'rocov2')['status'] == 'passed'
    for filename in ['report.json', 'junit.xml', 'summary.md']:
        text = (tmp_path / 'report' / filename).read_text()
        assert 'PRIVATE' not in text and 'private-case-' not in text and 'synthetic-key' not in text


@pytest.mark.parametrize('workers', [0, 129])
def test_invalid_concurrency_rejected(tmp_path, workers):
    with pytest.raises(ValueError, match='concurrency'):
        execute_concurrent(tmp_path, FakeModel(), concurrency=workers)


@pytest.mark.parametrize('budget', [0, -1, float('nan'), float('inf')])
def test_unbounded_or_invalid_wall_budget_rejected(tmp_path, budget):
    with pytest.raises(ValueError, match='max_run_seconds'):
        execute_concurrent(tmp_path, FakeModel(), concurrency=1, max_run_seconds=budget)


def test_concurrent_pacing_spaces_starts_without_serializing_requests(tmp_path, monkeypatch):
    import urllib.request
    from ama.model import Model
    from ama.runner import execute
    root = dataset(tmp_path, two=True)
    monkeypatch.setenv('TEST_MODEL_KEY', 'synthetic')
    source = Model('test', {'base_url': 'http://unused.invalid', 'model': 'test',
                            'api_key_env': 'TEST_MODEL_KEY'})
    starts = []
    lock = threading.Lock()
    active = peak = 0
    barrier = threading.Barrier(2)

    def send(request, timeout):
        nonlocal active, peak
        with lock:
            starts.append(time.monotonic())
            active += 1
            peak = max(peak, active)
        try:
            barrier.wait(timeout=3)
            return io.BytesIO(json.dumps({'choices': [{'message': {
                'role': 'assistant', 'content': answer('t1')}, 'finish_reason': 'stop'}]}).encode())
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(urllib.request, 'urlopen', send)
    run = execute(root, source, concurrency=2, max_run_seconds=10,
                  recovery={'request_interval_seconds': .04, 'max_episode_attempts': 1,
                            'max_rate_limit_recoveries': 0}, runs_root=tmp_path/'runs')
    manifest = json.loads((run/'manifest.json').read_text())
    assert peak == 2 and len(starts) == 4
    assert all(b-a >= .035 for a, b in zip(starts, starts[1:]))
    assert manifest['concurrency'] == 2
    assert manifest['request_interval_seconds'] == .04
    assert manifest['termination'] == 'completed'
    rows = [json.loads(x) for x in (run/'decisions.jsonl').read_text().splitlines()]
    assert len(rows) == 4 and all(r['decision']['turn_id'] == r['turn_id'] for r in rows)


def test_concurrent_pacing_rejects_retries_and_resume(tmp_path):
    from ama.runner import execute
    for options in [
        {'recovery': {'max_episode_attempts': 2}},
        {'recovery': {'max_episode_attempts': 1, 'max_rate_limit_recoveries': 0},
         'resume_runs': [tmp_path/'old']},
    ]:
        with pytest.raises(ValueError, match='no retries or resume'):
            execute(tmp_path, FakeModel(), concurrency=2, **options)


@pytest.mark.parametrize('finish_reason, expected_category', [
    ('length', 'model_output_truncated'), ('stop', 'model_output_invalid')])
def test_empty_final_response_is_not_labelled_service_failure(tmp_path, finish_reason, expected_category):
    class EmptyModel(FakeModel):
        def complete(self, history, tools=None):
            self.last_response_metadata = {'finish_reason': finish_reason}
            return {'role': 'assistant', 'content': None}
    root = dataset(tmp_path)
    episode = json.loads((root/'episodes.jsonl').read_text())
    episode['turns'] = episode['turns'][:1]
    (root/'episodes.jsonl').write_text(json.dumps(episode) + '\n')
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path/'runs',
                             model_factory=EmptyModel)
    manifest = json.loads((run/'manifest.json').read_text())
    lock = InputLock.model_validate({'schema': 'ama-regression-input-v1', 'benchmark': 'rocov2',
        'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'source_lock_sha256': '0'*64,
        'episode_ids': manifest['episode_ids'], 'expected_turns': manifest['expected_turns'],
        'files': {}, 'artifact_files': {}})
    result = assess_run(run, lock)
    result.update(benchmark='rocov2', inference_exit_code=1, scoring_exit_code=0)
    classify_scored_run(result, {})
    assert result['status'] == 'failed'
    assert result['category'] == expected_category
    assert result['output_diagnostics']['transport_error_calls'] == 0
    assert result['output_diagnostics']['empty_final_text_turns'] > 0
    assert result['checks']['all_turns_processed'] is False
    result['checks']['tools_and_cleanup_ok'] = False
    classify_scored_run(result, {})
    assert result['category'] == 'environment_failure'
