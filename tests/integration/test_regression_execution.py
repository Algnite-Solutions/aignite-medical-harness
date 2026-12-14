from tests.support import REPO
from tests.support.data import answer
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
from tests.support.fakes import FakeModel
from tests.support.data import dataset












@pytest.mark.loopback
def test_deadline_cleans_independent_real_http_tool_sessions(environment, tmp_path, monkeypatch):
    from ama.model import Model
    from ama.remote_tools.service import ToolsHTTPServer
    from tests.support.fakes import calls, call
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






def test_isolated_container_mounts_and_scoring_network(tmp_path):
    kwargs = dict(image='sha256:' + 'a' * 64, platform='linux/arm64', name='test',
                  source=tmp_path / 'src', inputs=tmp_path / 'inputs', artifacts=tmp_path / 'artifacts', runs=tmp_path / 'runs')
    infer = container_command(**kwargs, model_file=tmp_path / 'model.json', key_env='TEST_KEY')
    assert not any('/targets.jsonl' in x or '/eval.json' in x for x in infer)
    assert 'TEST_KEY' in infer and '--read-only' in infer
    keyless = container_command(**kwargs, model_file=tmp_path / 'model.json')
    assert None not in keyless and 'TEST_KEY' not in keyless
    judge = container_command(**kwargs, score_resources={'judge-replies.json': tmp_path / 'answers.json'})
    assert judge[judge.index('--network') + 1] == 'none'
    assert judge[judge.index('--entrypoint') + 1] == 'python'
    assert any('/dataset/judge-replies.json,readonly' in value for value in judge)
    assert 'TEST_KEY' not in judge and '/config/ama.json' not in ' '.join(judge)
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
def test_decision_contract_still_gates_deployment(tmp_path, failure):
    root = dataset(tmp_path)
    reply = 'unparseable output' if failure == 'unparseable' else json.dumps({
        'turn_id': 't1', 'answer': 'an answer',
        'citations': ['unreleased'] if failure == 'unreleased_citation' else [],
        'reasoning_summary': 'Synthetic summary.'})
    class RecordedModel(FakeModel):
        def complete(self, history, tools=None):
            self.last_response_metadata = {'finish_reason': 'stop'}
            return super().complete(history, tools)
    run = execute_concurrent(root, FakeModel(), concurrency=1, runs_root=tmp_path / 'runs',
                             model_factory=lambda: RecordedModel(reply, answer('t2')))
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
    assert result['status'] == 'passed' and result['category'] == 'accepted'
    assert result['deployment_eligible'] is False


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
    from tests.support.deployment import make_release
    source, out, site = bundle
    site['benchmarks']['mimic-cdm'] = {'enabled': True, 'view': 'interactive'}
    if cancel_run:
        monkeypatch.setitem(e.REGISTRY, 'z-later', e.REGISTRY['rocov2'])
        site['benchmarks']['z-later'] = site['benchmarks']['rocov2']
    site_file = tmp_path / 'site.json'; site_file.write_text(json.dumps(site))
    release = make_release(tmp_path / 'release')
    model_file = tmp_path / 'models.json'
    model_file.write_text(json.dumps({'models': {'fixture': {'base_url': 'http://unused.invalid/v1',
        'model': 'qwen-fixture', 'api_key_env': 'NO_KEY_READ'}}}))
    monkeypatch.setenv('NO_KEY_READ', 'synthetic-key-never-published')
    runtime = {'schema': 'ama-regression-execution-v1', 'model': 'fixture',
        'thinking_adapter': 'qwen_chat_template', 'model_capabilities': {'vision': True, 'tools': True},
        'model_config_file': str(model_file), 'release_manifest': str(release),
        'release_sha256': digest(release), 'platform': 'linux/arm64',
        'source_directory': str(REPO / 'src'), 'concurrency': 2,
        'budgets': {'sample': {'rocov2': {'max_calls_per_turn': 2, 'request_timeout_seconds': 2.0,
                                        'max_run_seconds': 10.0, 'evidence': 'unmeasured'}}}}
    runtime_file = tmp_path / 'execution.json'; runtime_file.write_text(json.dumps(runtime))
    monkeypatch.setattr(e, 'inspect_image', lambda *a: {})
    monkeypatch.setattr(e.urllib.request, 'urlopen', lambda *a, **k: io.BytesIO(b'{"data":[{"id":"qwen-fixture"}]}'))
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
                model.config = json.loads(mounts['/config/ama.json'].read_text())['models']['fixture']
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
    assert result['status'] == 'passed'
    assert result['deployment_eligible'] is False
    assert result['category'] == 'accepted'
    assert result['output_diagnostics']['missing_decision_'+('length' if finish_reason == 'length' else 'stop')+'_turns'] > 0
    assert result['output_diagnostics']['transport_error_calls'] == 0
    assert result['output_diagnostics']['empty_final_text_turns'] > 0
    assert result['checks']['all_turns_processed'] is True
    result['checks']['tools_and_cleanup_ok'] = False
    classify_scored_run(result, {})
    assert result['category'] == 'environment_failure'
