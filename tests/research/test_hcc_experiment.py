"""Isolation, prediction provenance, metric and interrupted-batch contracts."""
import io
import json
import os
import tomllib
from pathlib import Path

import pytest

from ama.hcc_codex import configuration, toml_value
from ama.hcc_dataset import prepare_case
from ama.hcc_experiment import collect_artifacts, historical_run, order_cases, prepare, write_json
from ama.hcc_metrics import concordance, uno_censoring_steps
from ama.hcc_sandbox import serve
from ama.importers.hcc_source import _sha
from tests.support.hcc import imported


@pytest.fixture
def exported(tmp_path):
    source, fixture = imported(tmp_path)
    eid = fixture['ids'][0]
    refs = tmp_path / 'references'; refs.mkdir()
    (refs / 'paper.txt').write_text('Synthetic method reference, no patient data.')
    hashes = {'paper.txt': _sha(refs / 'paper.txt')}
    return source, fixture, eid, refs, hashes


@pytest.mark.parametrize('entry', [
    '/Volumes/Shared/old-archive/runs/target_only/old-run',
    '/mnt/another-share/old-archive/runs/target_only/old-run',
    'runs/target_only/old-run',
])
def test_historical_run_uses_current_archive_mount(tmp_path, entry):
    history = tmp_path / 'current-mount' / 'archive'
    run = history / 'runs/target_only/old-run'
    run.mkdir(parents=True)
    assert historical_run(history, 'target_only', entry) == run


@pytest.mark.parametrize('entry', [
    '/outside/unrelated-run', 'runs/paper_code/old-run',
    'runs/target_only/..', 'runs/target_only/old-run/extra',
])
def test_historical_run_rejects_wrong_layout(tmp_path, entry):
    with pytest.raises(ValueError, match='historical run index'):
        historical_run(tmp_path, 'target_only', entry)


def test_historical_run_rejects_escape_and_missing_run(tmp_path):
    history = tmp_path / 'archive'
    (history / 'runs/target_only').mkdir(parents=True)
    outside = tmp_path / 'outside'; outside.mkdir()
    (history / 'runs/target_only/old-run').symlink_to(outside, target_is_directory=True)
    for name in ('old-run', 'missing-run'):
        with pytest.raises(ValueError, match='outside the supplied archive'):
            historical_run(history, 'target_only', 'runs/target_only/' + name)


def test_condition_projections_and_reference_hashes(exported, tmp_path):
    source, fixture, eid, refs, hashes = exported
    target = prepare_case(source, eid, tmp_path / 'target', condition='target_only')
    paper = prepare_case(source, eid, tmp_path / 'paper', condition='paper_code', references=refs, reference_hashes=hashes)
    t, p = Path(target['case_directory']), Path(paper['case_directory'])
    assert (t / 'inputs/target.json').read_bytes() == (p / 'inputs/target.json').read_bytes()
    assert target['shared_cohort'] is None and not (tmp_path / 'target/shared').exists()
    assert 'research_cohort' not in (t / 'inputs/episodes.jsonl').read_text()
    cfg = json.loads((t / 'research.json').read_text())
    assert {f['name'] for f in cfg['inputs']} == {'target.json', 'analysis-instructions.txt'}
    cfg = json.loads((p / 'research.json').read_text())
    assert {f['name'] for f in cfg['inputs']} == {'target.json', 'cohort.jsonl', 'analysis-instructions.txt', 'reference-paper.txt'}
    for root in (t, p):
        assert not any(q.name in {'targets.jsonl', 'eval.json', 'identity.bin'} for q in root.rglob('*'))
    (refs / 'paper.txt').write_text('Drift')
    with pytest.raises(ValueError, match='drift'):
        prepare_case(source, eid, tmp_path / 'bad', condition='paper_code', references=refs, reference_hashes=hashes)


def test_target_only_rejects_case_directory_symlink(exported, tmp_path):
    source, fixture, eid, refs, hashes = exported
    out = tmp_path / 'export'; out.mkdir()
    (out / 'cases').symlink_to(tmp_path / 'outside')
    with pytest.raises(ValueError, match='symlink'):
        prepare_case(source, eid, out, condition='target_only')


def endpoint(t, event='recurrence'):
    return {'time_days': t, 'event': event}


def test_harrell_ties_death_and_horizon():
    y = [endpoint(100), endpoint(100, 'competing_death'), endpoint(200), endpoint(900, 'censored')]
    c = concordance(y, [.8, .8, .3, .1])
    assert c['comparable_pairs'] == 4 and c['tied_time'] == 1
    assert c['value'] == .875
    assert concordance([endpoint(730), endpoint(900, 'censored')], [.8, .1], horizon=730)['value'] is None
    assert concordance([endpoint(100), endpoint(100)], [.8, .1])['reason'] == 'no_comparable_pairs'
    assert concordance(y, [.8, None, .3, .1])['value'] is None


def test_uno_reverse_km_ties_and_tau():
    train = [endpoint(100), endpoint(100, 'competing_death'), endpoint(200, 'censored'), endpoint(1000)]
    assert uno_censoring_steps(train)[0][1] == pytest.approx(2 / 3)
    # Event100 has weight(3/2)^2 with two comparable pairs, event300
    # has weight3^2 and one discordant pair: (2*2.25)/(2*2.25+9)=1/3.
    y = [endpoint(100), endpoint(300), endpoint(900, 'censored')]
    c = concordance(y, [.9, .1, .5], ipcw_reference=train)
    assert c['value'] == pytest.approx(1 / 3)
    assert c['weighted_denominator'] == pytest.approx(13.5)
    assert concordance(y, [.9, .1, .5], ipcw_reference=[endpoint(50, 'censored')])['reason'] == 'unsupported_censoring_weight'


def test_codex_permission_profile_keeps_base_and_live_search(tmp_path):
    cfg = configuration(tmp_path, tmp_path / 'case', 'additional only', 1234, tmp_path / 'src')
    parsed = tomllib.loads('\n'.join(k + '=' + toml_value(v) for k, v in cfg.items()))
    assert parsed['web_search'] == 'live'
    assert parsed['model_reasoning_effort'] == 'high'
    assert 'model_instructions_file' not in cfg and 'sandbox_mode' not in cfg
    fs = parsed['permissions']['hcc-case']['filesystem']
    assert fs[':root'] == 'deny' and fs[':minimal'] == 'read'
    assert fs[str(tmp_path / 'sandbox/input')] == 'read'
    assert parsed['permissions']['hcc-case']['network']['enabled'] is False
    assert parsed['shell_environment_policy']['inherit'] == 'none'


def test_mcp_protocol_and_error_preservation():
    class FakeAdapter:
        def invoke(self, name, arguments):
            if name != 'sandbox_budget':
                raise ValueError('denied')
            return {'executions_remaining': 24}
        def budget(self):
            return {'executions_remaining': 24}
    messages = [{'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-03-26'}},
                {'method': 'notifications/initialized'}, {'id': 2, 'method': 'tools/list'},
                {'id': 3, 'method': 'tools/call', 'params': {'name': 'sandbox_budget'}},
                {'id': 4, 'method': 'tools/call', 'params': {'name': 'read_arbitrary_host'}}]
    out = io.StringIO()
    serve(FakeAdapter(), io.StringIO('\n'.join(json.dumps(x) for x in messages)), out)
    rows = [json.loads(l) for l in out.getvalue().splitlines()]
    assert len(rows) == 4 and rows[0]['result']['capabilities'] == {'tools': {}}
    assert len(rows[1]['result']['tools']) == 4
    assert not rows[2]['result']['isError'] and rows[3]['result']['isError']


def fake_codex_artifacts(case, attempt, eid, risk=.2, method='synthetic executed arithmetic'):
    work = attempt / 'sandbox/work'; work.mkdir(parents=True)
    write_json(work / 'prediction.json', {'episode_id': eid, 'condition': 'target_only', 'risk_730d': risk,
        'method': method, 'target_features': ['Age'], 'validation': {}, 'limitations': ['synthetic']})
    write_json(work / 'analysis_manifest.json', {'analysis_kind': 'exploration', 'fit_patient_ids': []})
    write_json(work / 'literature.json', [])
    write_json(attempt / 'decision.json', {'turn_id': 't1', 'answer': {'risk_730d': risk},
                                         'citations': ['preoperative_history'], 'reasoning_summary': 'synthetic'})
    (attempt / 'sandbox/events.jsonl').write_text(json.dumps({'kind': 'sandbox_exec', 'exit_code': 0,
        'command_number': 1, 'output_sha256': {p.name: _sha(p) for p in work.glob('*.json')}}) + '\n')
    return work


def test_prediction_is_bound_to_executed_bytes_and_patient(exported, tmp_path):
    source, fixture, eid, refs, hashes = exported
    case = Path(prepare_case(source, eid, tmp_path / 'out', condition='target_only')['case_directory'])
    good = tmp_path / 'good'; fake_codex_artifacts(case, good, eid)
    assert collect_artifacts(case, good, 'codex')['risk_730d'] == .2
    structured = tmp_path / 'structured'
    fake_codex_artifacts(case, structured, eid, method={'formula': 'synthetic arithmetic', 'parameters': {'x': .2}})
    assert collect_artifacts(case, structured, 'codex')['risk_730d'] == .2
    bad = tmp_path / 'bad'; work = fake_codex_artifacts(case, bad, eid)
    value = json.loads((work / 'prediction.json').read_text()); value['risk_730d'] = .3
    write_json(work / 'prediction.json', value)
    with pytest.raises(ValueError, match='not bound'):
        collect_artifacts(case, bad, 'codex')
    wrong = tmp_path / 'wrong'; fake_codex_artifacts(case, wrong, fixture['ids'][1])
    with pytest.raises(ValueError, match='mismatch'):
        collect_artifacts(case, wrong, 'codex')


def test_resume_never_retries_started_combinations(tmp_path, monkeypatch):
    import ama.hcc_experiment as module
    ids = ['synthetic-a', 'synthetic-b']
    schedule = order_cases(ids)
    assert len({r['key'] for r in schedule}) == 8
    assert [r['episode_id'] for r in schedule] == [ids[0]] * 4 + [ids[1]] * 4
    assert schedule[4]['platform'] == 'codex' and schedule[4]['condition'] == 'target_only'
    manifest = {'order': schedule, 'codex': {'cli': '/fake', 'version': 'v', 'cli_sha256': 'x'}, 'synthetic_smoke': False}
    monkeypatch.setattr(module, 'load_frozen', lambda *a, **kw: manifest)
    monkeypatch.setattr(module, '_sha', lambda p: 'x')
    monkeypatch.setattr(module.subprocess, 'run', lambda *a, **kw: type('P', (), {'stdout': 'v'})())
    monkeypatch.setattr(module, 'preflight', lambda c: None)
    monkeypatch.setattr(module.ResearchConfig, 'load', lambda *a: None)
    started = tmp_path / 'attempts' / schedule[0]['key']; started.mkdir(parents=True)
    write_json(started / 'started.json', schedule[0])
    calls = []
    def launch(case, attempt, **kwargs):
        calls.append(attempt.name)
        return {'returncode': 1, 'timed_out': False}
    import ama.hcc_codex as codex
    monkeypatch.setattr(codex, 'run_codex', launch)
    monkeypatch.setattr(module, 'run_ama', lambda case, attempt, root: launch(case, attempt))
    p = tmp_path / 'executed-source/prompts/codex-ama.md'; p.parent.mkdir(parents=True); p.write_text('synthetic')
    result = module.run(tmp_path, max_new=1)
    assert result['terminal_attempts'] == 2 and calls == [schedule[1]['key']]
    assert json.loads((started / 'status.json').read_text())['status'] == 'interrupted'
    module.run(tmp_path, max_new=1)
    assert calls == [schedule[1]['key'], schedule[2]['key']]


def test_ama_only_order_rotates_conditions_without_codex():
    schedule = order_cases(['synthetic-a', 'synthetic-b'], ('ama',))
    assert [(r['episode_id'], r['platform'], r['condition']) for r in schedule] == [
        ('synthetic-a', 'ama', 'target_only'), ('synthetic-a', 'ama', 'paper_code'),
        ('synthetic-b', 'ama', 'paper_code'), ('synthetic-b', 'ama', 'target_only')]
    for platforms in ((), ('ama', 'ama'), ('unsupported',)):
        with pytest.raises(ValueError, match='platforms'):
            order_cases([], platforms)


def test_ama_only_prepare_freezes_selected_model_without_cli(exported, tmp_path, monkeypatch):
    import ama.hcc_experiment as module
    source, fixture, eid, refs, hashes = exported
    history = tmp_path / 'history'; history.mkdir()
    import shutil
    shutil.copytree(refs, history / 'references')
    write_json(history / 'frozen-config.json', {'reference_hashes': hashes})
    settings = {'model': 'Sage-A1.5', 'base_url': 'https://synthetic.invalid/v1',
                'api_key_env': 'SYNTHETIC_KEY', 'temperature': 1.0, 'max_tokens': 8192}
    registry = tmp_path / 'models.json'
    write_json(registry, {'models': {'discovery-sage-a1.5': settings}})
    monkeypatch.setattr(module, 'docker', lambda *a: type('P', (), {
        'stdout': json.dumps([{'Id': 'sha256:synthetic', 'Architecture': 'arm64'}])})())
    def no_cli(*a, **kw):
        raise AssertionError('AMA-only preparation must not invoke Codex')
    monkeypatch.setattr(module.subprocess, 'run', no_cli)
    root = tmp_path / 'experiment'
    result = prepare(source, history, root, image='synthetic', model_config=registry,
                     ama_model='discovery-sage-a1.5', platforms=('ama',), synthetic_smoke=True)
    frozen = json.loads((root / 'experiment.json').read_text())
    assert result['attempts'] == 2 and result['ama_model'] == 'discovery-sage-a1.5'
    assert frozen['platforms'] == ['ama'] and frozen['codex'] == {'enabled': False}
    assert frozen['ama']['model'] == settings
    assert json.loads((root / 'model-config.json').read_text()) == {'models': {'discovery-sage-a1.5': settings}}
    assert all(r['platform'] == 'ama' for r in frozen['order'])
    case = root / 'prepared/paper_code/cases' / frozen['episode_ids'][0]
    assert json.loads((case / 'research.json').read_text())['inherit_parent_model'] is True


def test_ama_worker_uses_selected_model(tmp_path, monkeypatch):
    import ama.hcc_experiment as module
    import ama.cli as cli
    import ama.model as models
    import ama.runner as runner
    case = tmp_path / 'case'; case.mkdir()
    write_json(case / 'case.json', {'episode_id': 'synthetic-a'})
    model = object(); requested = []; executed = []
    monkeypatch.setattr(cli, '_load_dotenv', lambda: None)
    monkeypatch.setattr(module.signal, 'signal', lambda *a: None)
    def factory(alias, config, timeout):
        requested.append((alias, config, timeout)); return model
    monkeypatch.setattr(models.Model, 'from_config', factory)
    monkeypatch.setattr(runner, 'execute', lambda *a, **kw: executed.append((a, kw)))
    registry = tmp_path / 'models.json'
    module.ama_worker(case, tmp_path / 'attempt', registry, 'discovery-sage-a1.5')
    assert requested == [('discovery-sage-a1.5', registry, 120)]
    assert executed[0][0] == (case / 'inputs', model)
    assert executed[0][1]['research_config'] == case / 'research.json'
    assert executed[0][1]['max_calls'] == 8


@pytest.mark.parametrize('explicit_bundle', [False, True])
def test_prepare_cli_without_history_uses_only_locked_references(exported, tmp_path, monkeypatch, capsys, explicit_bundle):
    import shutil
    import ama.hcc_experiment as module
    source, fixture, eid, refs, hashes = exported
    bundle = tmp_path / 'reference-only' if explicit_bundle else source.parent / 'history' / module.REFERENCE_BUNDLE
    shutil.copytree(refs, bundle / 'references')
    # No episode list, predictions, run index, metrics or historical results needed.
    write_json(bundle / 'frozen-config.json', {'reference_hashes': hashes})
    monkeypatch.setattr(module, 'docker', lambda *a: type('P', (), {
        'stdout': json.dumps([{'Id': 'sha256:synthetic', 'Architecture': 'arm64'}])})())
    root = tmp_path / 'experiment'
    argv = ['prepare', '--source', str(source), '--out', str(root), '--platforms', 'ama']
    if explicit_bundle:
        argv += ['--reference-bundle', str(bundle)]
    module.main(argv)
    assert json.loads(capsys.readouterr().out)['attempts'] == 34
    frozen = module.load_frozen(root)
    assert frozen['episode_ids'] == json.loads((source / 'split-lock.json').read_text())['previous17_ids']
    assert frozen['historical_comparison'] is False and not (root / 'history').exists()
    assert frozen['reference_hashes'] == hashes
    assert frozen['reference_bundle']['lock_sha256'] == _sha(bundle / 'frozen-config.json')
    case = root / 'prepared/paper_code/cases' / frozen['episode_ids'][0]
    assert (case / 'inputs/reference-paper.txt').read_bytes() == (refs / 'paper.txt').read_bytes()
    assert not (root / 'attempts').exists()


@pytest.mark.parametrize('failure', ['missing', 'empty', 'drift'])
def test_prepare_without_history_still_requires_intact_references(exported, tmp_path, failure):
    import shutil
    source, fixture, eid, refs, hashes = exported
    bundle = tmp_path / 'reference-only'
    if failure != 'missing':
        shutil.copytree(refs, bundle / 'references')
        write_json(bundle / 'frozen-config.json', {'reference_hashes': {} if failure == 'empty' else hashes})
        if failure == 'drift':
            (bundle / 'references/paper.txt').write_text('changed')
    root = tmp_path / 'experiment'
    with pytest.raises(ValueError, match={'missing': '--reference-bundle', 'empty': 'reference_hashes', 'drift': 'drift'}[failure]):
        prepare(source, None, root, image='synthetic', platforms=('ama',), reference_bundle=bundle)
    assert not root.exists()


def test_ama_only_run_does_not_require_codex(tmp_path, monkeypatch):
    import ama.hcc_experiment as module
    schedule = order_cases(['synthetic-a'], ('ama',))
    manifest = {'order': schedule, 'platforms': ['ama'], 'synthetic_smoke': False}
    write_json(tmp_path / 'experiment.json', manifest)
    monkeypatch.setattr(module, 'load_frozen', lambda *a, **kw: manifest)
    monkeypatch.setattr(module, 'preflight', lambda c: None)
    monkeypatch.setattr(module.ResearchConfig, 'load', lambda *a: None)
    def no_cli(*a, **kw):
        raise AssertionError('AMA-only batch must not invoke Codex')
    monkeypatch.setattr(module.subprocess, 'run', no_cli)
    monkeypatch.setattr(module, 'run_ama', lambda *a: {'returncode': 1, 'timed_out': False})
    assert module.run(tmp_path) == {'terminal_attempts': 2, 'predictions_frozen': True}
    assert all(json.loads((tmp_path/'attempts'/r['key']/'status.json').read_text())['status']=='failed' for r in schedule)


@pytest.mark.research_docker
@pytest.mark.skipif(os.environ.get('RUN_RESEARCH_DOCKER') != '1', reason='explicit Docker opt-in required')
def test_hcc_snf_survival_and_execution_hashes(tmp_path):
    from ama.research.budget import Deadline
    from ama.research.config import ResearchConfig
    from ama.research.runtime import DockerRuntime
    (tmp_path / 'input').mkdir()
    cfg = ResearchConfig(image=os.environ.get('AMA_RESEARCH_IMAGE', 'ama-hcc-scientific:20261109'), data_class='synthetic')
    events = []
    runtime = DockerRuntime(cfg, tmp_path, Deadline(300, 30), lambda kind, **kw: events.append({'kind': kind, **kw}))
    try:
        runtime.start()
        result = runtime.execute('''Rscript --vanilla - <<'R'
library(SNFtool); library(survival); library(jsonlite)
set.seed(11)
x <- matrix(rnorm(90),30,3); y <- matrix(rnorm(120),30,4)
a <- affinityMatrix(sqrt(dist2(x,x)),5,0.5)
b <- affinityMatrix(sqrt(dist2(y,y)),5,0.5)
w <- SNF(list(a,b),5,5); groups <- spectralClustering(w,3)
stopifnot(length(groups)==30, length(unique(groups))==3)
fit <- survfit(Surv(c(100,200,900),c(1,0,0))~1)
risk <- 1-summary(fit,times=730,extend=TRUE)$surv
stopifnot(abs(risk-1/3)<1e-12)
write(toJSON(list(risk_730d=unname(risk)),auto_unbox=TRUE,digits=NA),'prediction.json')
saveRDS(groups,'groups.rds')
R
python - <<'P'
import numpy,pandas,scipy,sklearn,lifelines,json
assert abs(json.load(open('prediction.json'))['risk_730d']-1/3)<1e-12
P''')
        assert result['exit_code'] == 0, result
        assert runtime.execute("Rscript --vanilla -e 'stopifnot(length(readRDS(\"groups.rds\"))==30)' ")['exit_code'] == 0
        successful = [e for e in events if e['kind'] == 'sandbox_exec']
        assert successful[-1]['output_sha256']['prediction.json'] == _sha(tmp_path / 'work/prediction.json')
    finally:
        runtime.close()


@pytest.mark.parametrize('platforms', [None, ('ama',)])
@pytest.mark.parametrize('with_history', [False, True])
def test_evaluation_freeze_missing_predictions_pairs_and_history(tmp_path, platforms, with_history):
    from ama.hcc_evaluation import evaluate
    from ama.hcc_experiment import SCHEMA
    source, fixture = imported(tmp_path / 'data')
    ids = sorted(fixture['ids'][:17])
    root = tmp_path / 'experiment'; root.mkdir()
    manifest = {'schema': SCHEMA, 'source': str(source), 'episode_ids': ids, 'research_count': 5,
        'files': {}, 'source_files': {n: _sha(source / n) for n in ('data-lock.json', 'split-lock.json', 'targets.jsonl', 'eval.json')}}
    if platforms is not None:
        manifest.update(platforms=list(platforms), ama={'model_alias':'discovery-sage-a1.5',
                        'model':{'model':'Sage-A1.5','temperature':1.0,'max_tokens':8192}})
    write_json(root / 'experiment.json', manifest)
    (root / 'experiment.sha256').write_text(_sha(root / 'experiment.json') + '\n')
    for platform in platforms or ('ama', 'codex'):
        for condition in ('target_only', 'paper_code'):
            for i, eid in enumerate(ids):
                attempt = root / 'attempts' / (platform + '--' + condition + '--' + eid)
                missing = platform == 'codex' and condition == 'target_only' and i == 0
                write_json(attempt / 'status.json', {'episode_id': eid, 'platform': platform,
                    'status': 'failed' if missing else 'completed', 'failure': 'synthetic timeout' if missing else None,
                    'elapsed_seconds': 1, 'executions': 1, 'usage': {'total_tokens': 10}, 'usage_complete': True})
                if missing:
                    continue
                accepted = attempt / 'accepted'
                risk = .2 + i / 100
                write_json(accepted / 'prediction.json', {'episode_id': eid, 'condition': condition, 'risk_730d': risk})
                write_json(accepted / 'decision.json', {'answer': {'risk_730d': risk}})
                write_json(accepted / 'analysis_manifest.json', {'fit_patient_ids': []})
                write_json(accepted / 'literature.json', [])
                write_json(accepted / 'binding.json', {'files': {p.name: _sha(p) for p in accepted.iterdir()}})
    if with_history:
        historical = {}
        for condition in ('target_only', 'paper_code'):
            historical[condition] = {'full_population_brier': .123, 'total_seconds': 17, 'executions': 17,
                                    'cost': {'reported_tokens': 100, 'model_calls_with_missing_token_usage': 0}}
            for eid in ids:
                write_json(root / 'history' / condition / eid / 'decision.json', {'answer': {'risk_730d': .3}})
        write_json(root / 'history/original-results-summary.json', {'conditions': historical})
    write_json(root / 'predictions-frozen.json', {'experiment_sha256': _sha(root / 'experiment.json'),
        'files': {str(p.relative_to(root)): _sha(p) for p in (root / 'attempts').rglob('*.json')}})
    result = evaluate(root)
    groups = (4 if platforms is None else 2) + (2 if with_history else 0)
    assert result['groups'] == groups
    scored = json.loads((root / 'evaluation/results.json').read_text())
    if platforms is None:
        incomplete = scored['summaries']['codex/target_only']
        assert incomplete['completed'] == 16 and incomplete['ipcw_brier_730'] is None
        assert incomplete['harrell_full']['value'] is None and incomplete['uno_730']['value'] is None
        assert len(scored['common_all_ids']) == 16
        assert incomplete['excluded'][ids[0]] == 'synthetic timeout'
    else:
        assert len(scored['common_all_ids']) == 17
        assert 'codex/target_only' not in scored['summaries']
        report = (root / 'evaluation/README.md').read_text()
        assert 'Sage-A1.5' in report and '共 34 次' in report
        assert 'AMA使用sol/' not in report
    assert scored['historical_comparison'] is with_history
    if with_history:
        assert scored['summaries']['historical/paper_code']['original_reported_metrics']['full_population_brier'] == .123
    else:
        assert not any(k.startswith('historical/') for k in scored['summaries'])
        assert '-historical' not in (root / 'evaluation/patients.csv').read_text().splitlines()[0]
        assert '未启用历史对照' in (root / 'evaluation/README.md').read_text()
        assert not (root / 'history').exists()
    assert scored['summaries']['ama/paper_code']['ipcw_brier_730'] is not None
    assert len(scored['paired']) == groups * (groups - 1) // 2
    tamper = next((root / 'attempts').glob('*/accepted/prediction.json'))
    tamper.write_text('{}')
    with pytest.raises(ValueError, match='changed after freezing'):
        evaluate(root)
