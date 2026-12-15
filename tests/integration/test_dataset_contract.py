from tests.support.regression import preflight_execution
"""Every catalog importer must pass the real offline lifecycle; no keys or NAS."""
import argparse
import importlib
import json
from pathlib import Path
import re
import shutil
import time

import pytest

from ama.catalog import REGISTRY, suite_directory
from ama.cli import _eval_run
from ama.data import load_dataset
from ama.evaluation.answer import OpenQAEvaluator
from ama.importers import register_importers
from ama.regression.cli import check, default_site
from ama.regression.config import RegressionError, Site
from ama.regression.inputs import BASE_FILES, InputLock, digest, read_json
from ama.regression.layout import load_scope
from ama.regression.prepare import prepare_bundle
from ama.runner import execute
from ama.scorer import REGISTRY as SCORERS
from tests.support.dataset_contracts import BUILDERS, generic_lock, write
from tests.support.fakes import FakeModel, call, calls, decision


def test_catalog_and_importer_registration_are_complete():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers()
    register_importers(commands)
    assert set(commands.choices) == set(REGISTRY) == set(BUILDERS)
    assert {name for name, entry in default_site().benchmarks.items() if entry.enabled} == {
        'mimic-cdm', 'mimic-cxr'}
    for name, spec in REGISTRY.items():
        assert re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*', name)
        if name == 'mimic-cdm':
            assert spec.scorer == OpenQAEvaluator.name
        else:
            assert spec.scorer in SCORERS
        importer = importlib.import_module('ama.importers.' + spec.importer)
        assert callable(importer.configure_cli) and callable(importer.import_from_cli)
        for suite in ('sample', 'full'):
            version = getattr(spec, suite + '_version')
            count = getattr(spec, suite + '_count')
            assert (version and count and count > 0) or (version is None and count is None and spec.unavailable)
        if spec.sample_count and spec.sample_count != 100:
            assert spec.sample_exception
        if spec.tools:
            assert spec.tool_files and spec.tool_names and spec.tool_module
            assert callable(importlib.import_module(spec.tool_module).make_tools)


def runtime_projection(out, source, runtime):
    runtime.mkdir()
    for name in BASE_FILES:
        shutil.copyfile(out / 'inputs' / name, runtime / name)
    if (source / 'artifacts').exists():
        shutil.copytree(source / 'artifacts', runtime / 'artifacts')


@pytest.mark.parametrize('name', sorted(BUILDERS))
def test_import_prepare_check_fake_run_standard_eval(name, tmp_path, monkeypatch):
    source, lock, options = BUILDERS[name](tmp_path, monkeypatch)
    nas = tmp_path  # All resource references in the manifest are NAS-relative.
    prepare_bundle(source=source, nas_root=nas, benchmark=name, suite='sample', source_lock=lock, **options)
    out = suite_directory(nas, name, 'sample')
    scope = load_scope(nas, name, 'sample')
    assert scope.inputs.directory == str(out.relative_to(nas) / 'inputs')
    assert not (out / 'inputs/targets.jsonl').exists()
    assert (out / 'tools').exists() == REGISTRY[name].tools
    configured = scope.model_dump()
    configured['model'] = {'alias': 'fake', 'base_url': 'https://never.invalid/v1', 'model': 'fake',
                           'api_key_env': 'NO_KEYS', 'vision': True, 'tools': True}
    configured['budget'] = {'max_calls_per_turn': 3, 'request_timeout_seconds': 1.0}
    site = Site.model_validate({'schema': 'ama-regression-site-v1', 'nas_root': str(nas),
        'benchmarks': {name: {'enabled': True, 'sample': configured,
                            **({'view': 'interactive'} if name == 'mimic-cdm' else {})}}})
    execution = preflight_execution(tmp_path, capabilities={'vision': True, 'tools': True},
        budgets={'sample': {name: configured['budget']}})
    result = check(site, names=[name], execution_file=execution)['benchmarks'][0]
    assert result['status'] == 'ready'
    input_lock = InputLock.model_validate(read_json(out / 'inputs/input-lock.json'))
    original = load_dataset(source, with_targets=True)
    if name == 'mimic-cdm':
        assert original.info.splits['sample'] == input_lock.episode_ids
        original.episodes = original.select(split='sample')
    else:
        original.episodes = [original.select(episode_id=eid)[0] for eid in input_lock.episode_ids]
    if REGISTRY[name].tools:
        tool_module = importlib.import_module(REGISTRY[name].tool_module)
        assert {tool.name for tool in tool_module.make_tools(source, original.episodes[0].id)} == set(REGISTRY[name].tool_names)
    runtime = tmp_path / 'runtime'
    runtime_projection(out, source, runtime)
    tools_path = None
    if REGISTRY[name].tools:
        tools_path = tmp_path / 'tools.py'
        tools_path.write_text(f'from {REGISTRY[name].tool_module} import make_tools as factory\n'
                              f'def make_tools(dataset_dir, episode_id):\n    return factory({str(source)!r}, episode_id)\n')
    replies = []
    for episode in original.episodes:
        for turn in episode.turns:
            if name == 'medagentbench':
                from tests.support.medagentbench import golden
                answers, actions = golden()
                task = int(episode.id.split('_')[0][4:])
                if actions[task]:
                    replies.append(calls(*(call(tool, json.dumps(arguments), id=f'call-{index}')
                                           for index, (tool, arguments) in enumerate(actions[task]))))
                answer = answers[task]
            else:
                answer = original.targets[episode.id].turns[turn.id]['answer']
                if name == 'mimic-cdm':
                    replies.append(calls(call('physical_examination', '{}')))
            replies.append(decision(turn.id, answer))
    run = execute(runtime, FakeModel(*replies), runs_root=tmp_path / 'runs', tools_path=tools_path)
    # References enter the score-only projection after fake inference completes.
    from ama.regression.execution import score_lock, project_targets, scoring_tool_resources
    scoring = score_lock(scope, name=name, suite='sample', base=nas)
    project_targets(scope, input_lock, scoring, runtime / 'targets.jsonl', base=nas)
    shutil.copyfile(source / 'eval.json', runtime / 'eval.json')
    for filename, resource in scoring_tool_resources(scope, scoring, nas).items():
        shutil.copyfile(resource, runtime / filename)
    if name == 'mimic-cdm':
        from ama.regression import open_qa
        from ama.regression.execution import scoring_report
        assert len(original.targets) == 104 and len(original.episodes) == 100
        judge = FakeModel('invalid', '{"verdict":"partial"}', *['{"verdict":"correct"}'] * 99)
        models = read_json('ama.json')['models']
        config = open_qa.judge_config(models)
        assert config == models[open_qa.load_rules(runtime / 'eval.json').answer.judge_model]
        monkeypatch.setattr(open_qa, 'Model', lambda *a, **kw: judge)
        replies = runtime / 'judge-replies.json'
        resources = {'targets.jsonl': runtime / 'targets.jsonl', 'eval.json': runtime / 'eval.json'}
        assert open_qa.record_replies(run, input_lock, out / 'inputs', resources, config, replies,
                                      timeout=30, deadline=time.monotonic() + 60) == 101
        for history, _ in judge.requests:
            data = json.loads(history[-1]['content'])
            assert set(data) == {'question', 'candidate_answer', 'reference_answer'}
            assert json.loads(data['candidate_answer']) == {
                'diagnosis': data['reference_answer'], 'reasoning_summary': ''}
        assert 'base_url' not in read_json(replies)['config']
        report = open_qa.score_offline(run, runtime)
        assert len(judge.requests) == 101
        metrics, relative = scoring_report(run, name, 100)
        assert run / relative == report / 'metrics.json'
        assert metrics['scored']['aggregate']['open_qa_score'] == {'num': 99.5, 'den': 100, 'value': .995}
        assert not (run / 'metrics.json').exists()
        return
    assert _eval_run(run) == 0
    scored = read_json(run / 'metrics.json')['scored']
    decisions = {}
    for line in (run / 'decisions.jsonl').read_text().splitlines():
        row = json.loads(line)
        decisions.setdefault(row['episode_id'], []).append(row)
    histories = read_json(run / 'messages.json')
    expected = SCORERS[REGISTRY[name].scorer](original, decisions, histories=histories)
    assert scored['per_episode'] == expected['per_episode']
    for key, value in expected['aggregate'].items():
        assert scored['aggregate'][key] == value
    if name == 'medagentbench':
        assert scored['aggregate']['task_success']['value'] == 1
        with pytest.raises(ValueError, match='requires messages.json histories'):
            SCORERS['medagentbench'](original, decisions)
        tool_lock = read_json(out / 'tools/tool-data.json')
        assert set(tool_lock['files']) == {'patients.jsonl', 'cases.jsonl'}
        assert tool_lock['files']['patients.jsonl'] == digest(source / 'patients.jsonl')


def test_standard_layout_rejects_incomplete_overwrite_drift_and_other_suite(tmp_path, monkeypatch):
    source, lock, options = BUILDERS['rocov2'](tmp_path, monkeypatch)
    kwargs = dict(source=source, nas_root=tmp_path, benchmark='rocov2', suite='sample', source_lock=lock)
    prepare_bundle(**kwargs)
    out = suite_directory(tmp_path, 'rocov2', 'sample')
    with pytest.raises(RegressionError, match='output_exists'):
        prepare_bundle(**kwargs)
    with pytest.raises(OSError):
        load_scope(tmp_path, 'rocov2', 'full')
    marker = out / 'prepared.json'; marker.chmod(0o644); marker.unlink()
    with pytest.raises(OSError):
        load_scope(tmp_path, 'rocov2', 'sample')
    # A renamed sample directory cannot stand in for full.
    out.rename(out.with_name('full'))
    with pytest.raises(OSError):
        load_scope(tmp_path, 'rocov2', 'full')


def test_failed_validation_leaves_no_completed_output(tmp_path, monkeypatch):
    source, lock, options = BUILDERS['rocov2'](tmp_path, monkeypatch)
    def invalid(*args, **kwargs):
        raise RegressionError('selected_targets_identity_mismatch')
    monkeypatch.setattr('ama.regression.execution.project_targets', invalid)
    with pytest.raises(RegressionError, match='selected_targets_identity_mismatch'):
        prepare_bundle(source=source, nas_root=tmp_path, benchmark='rocov2', suite='sample', source_lock=lock)
    assert not suite_directory(tmp_path, 'rocov2', 'sample').exists()


def test_disabled_standard_benchmark_never_accesses_nas(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('disabled benchmark accessed a file')
    site = Site.model_validate({'schema': 'ama-regression-site-v1', 'nas_root': str(tmp_path),
                                'benchmarks': {'medagentbench': {'enabled': False}}})
    monkeypatch.setattr(Path, 'open', forbidden)
    assert all(row['status'] == 'disabled' for row in check(site)['benchmarks'])


@pytest.mark.parametrize('attack', ['manifest_drift', 'unsafe_path', 'mixed_targets', 'sample_as_full'])
def test_standard_manifest_rejects_invalid_bindings(tmp_path, monkeypatch, attack):
    source, lock, options = BUILDERS['rocov2'](tmp_path, monkeypatch)
    prepare_bundle(source=source, nas_root=tmp_path, benchmark='rocov2', suite='sample', source_lock=lock)
    out = suite_directory(tmp_path, 'rocov2', 'sample')
    if attack == 'sample_as_full':
        out.rename(out.with_name('full'))
        with pytest.raises(RegressionError, match='prepared_manifest_drift'):
            load_scope(tmp_path, 'rocov2', 'full')
        return
    manifest_file = out / 'manifest.json'; manifest_file.chmod(0o644)
    if attack == 'manifest_drift':
        manifest_file.write_text(manifest_file.read_text() + '\n')
    else:
        manifest = read_json(manifest_file)
        field = 'targets_file'
        manifest['scope']['evaluation'][field] = ('../targets.jsonl' if attack == 'unsafe_path'
            else str((out / 'inputs/targets.jsonl').relative_to(tmp_path)))
        write(manifest_file, manifest)
        marker = out / 'prepared.json'; marker.chmod(0o644)
        value = read_json(marker); value['manifest_sha256'] = digest(manifest_file); write(marker, value)
    with pytest.raises(RegressionError):
        load_scope(tmp_path, 'rocov2', 'sample')


def test_medagentbench_full_scope_and_original_sample_exception(tmp_path, monkeypatch):
    source, sample_lock, options = BUILDERS['medagentbench'](tmp_path, monkeypatch)
    value = read_json(sample_lock)
    value.update(suite='full', version=REGISTRY['medagentbench'].full_version,
                 episode_ids=load_dataset(source).info.splits['test'])
    full_lock = tmp_path / 'full-lock.json'; write(full_lock, value)
    result = prepare_bundle(source=source, nas_root=tmp_path, benchmark='medagentbench',
                           suite='full', source_lock=full_lock)
    assert result['episodes'] == 300
    assert load_scope(tmp_path, 'medagentbench', 'full').version == 'test300-v1'
    # Thirty tasks from another selection cannot claim to be the original sample.
    value.update(suite='sample', episode_ids=value['episode_ids'][:30])
    wrong = tmp_path / 'wrong-sample.json'; write(wrong, value)
    with pytest.raises(RegressionError, match='source_scope_invalid'):
        prepare_bundle(source=source, nas_root=tmp_path, benchmark='medagentbench',
                       suite='sample', source_lock=wrong)


def test_importer_without_catalog_registration_is_rejected(monkeypatch):
    from dataclasses import replace
    monkeypatch.setitem(REGISTRY, 'unregistered', replace(REGISTRY['rocov2']))
    with pytest.raises(ValueError, match='Every importer'):
        register_importers(argparse.ArgumentParser().add_subparsers())
