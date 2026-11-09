import json
from pathlib import Path

import pytest

from ama.data import load_dataset
from ama.hcc_dataset import prepare_case, validate_decision
from ama.hcc_score import censor_survival, censor_probability, score_hcc
from ama.importers.hcc_prognosis import build, load_split
from ama.importers.hcc_source import align_rows, audit_endpoint, _sha
from tests.support.hcc import imported, source_fixture


@pytest.mark.parametrize('rfs,remark,rtime,os_status,ostime,expected', [
    (1, '肝内转移', 730, 0, 900, (True, 'recurrence', 1)),
    (1, '死亡', 730, 1, 730, (True, 'competing_death', 0)),
    (0, None, 729, 0, 900, (True, 'censored', None)),
    (0, None, 300, 1, 700, (True, 'censored', None)),
    (0, None, 800, 0, 900, (True, 'censored', 0)),
    (1, '肝内转移', 900, 0, 800, (False, None, None)),
])
def test_endpoint_boundaries(rfs, remark, rtime, os_status, ostime, expected):
    result = audit_endpoint({'RFS_status': rfs, '复发事件：原位复发、肝内转移、肝外转移、死亡': remark,
                            'RFS_time': rtime, 'OS_status': os_status, 'OS_time': ostime})
    assert (result['valid'], result.get('event'), result.get('outcome_730d')) == expected


def test_alignment_uses_fields_not_order_and_rejects_ambiguity():
    a = {'ID': 'a', 'pathology': 'HCC', 'Age': 40}
    b = {**a, 'ID': 'b', 'Age': 50}
    baseline = [{**b, 'patient_id': 'B'}, {**a, 'patient_id': 'A'}]
    assert [(r['ID'], pid) for r, pid in align_rows([a, b], baseline)] == [('a', 'A'), ('b', 'B')]
    with pytest.raises(ValueError, match='duplicate or ambiguous'):
        align_rows([a, b], baseline + [baseline[0]])


def test_reverse_km_tie_and_left_limit():
    steps = censor_survival([{'time_days': t, 'event': event} for t, event in
                            [(100, 'recurrence'), (100, 'censored'), (200, 'competing_death'), (800, 'censored')]])
    assert censor_probability(steps, 100) == 1
    assert censor_probability(steps, 730) == pytest.approx(2 / 3)


def test_reproducible_import_and_partition(tmp_path):
    source, paths = imported(tmp_path)
    other = tmp_path / 'again'
    report = build(paths['clinical'], paths['radiomics'], other, identity_key=paths['key'], split_lock=paths['lock'])
    assert report['eligible'] == 90 and report['validation_count'] == 85 and report['research_count'] == 5
    for name in ['dataset.json', 'episodes.jsonl', 'research/cohort.jsonl', 'eval.json', 'data-lock.json']:
        assert (source / name).read_bytes() == (other / name).read_bytes()
    research = [json.loads(s) for s in (source / 'research/cohort.jsonl').read_text().splitlines()]
    ds = load_dataset(source, with_targets=True)
    assert not set(ds.targets) & {r['id'] for r in research}
    assert len(ds.info.splits['historical17']) == 17
    assert any(not r['features'] for r in research)
    assert all('postoperative_research_only' not in r and 'MVI' not in r['clinical'] for r in research)
    assert all('endpoint' not in json.loads(p.read_text()) for p in (source / 'research/targets').iterdir())


@pytest.mark.parametrize('change', ['source', 'key', 'overlap', 'duplicate'])
def test_import_rejects_drift_before_writing(tmp_path, change):
    p = source_fixture(tmp_path / 'raw')
    if change == 'source':
        with (p['radiomics'] / 'baseline.csv').open('a') as f: f.write('\n')
    elif change == 'key':
        p['key'].write_bytes(b'different-private-key-for-this-test')
    else:
        lock = json.loads(p['lock'].read_text())
        lock['research_ids'].append(lock['validation_ids'][0] if change == 'overlap' else lock['research_ids'][0])
        lock['research_ids'].sort(); p['lock'].write_text(json.dumps(lock))
    out = tmp_path / 'bad'
    with pytest.raises(ValueError):
        build(p['clinical'], p['radiomics'], out, identity_key=p['key'], split_lock=p['lock'])
    assert not out.exists()


def test_prepare_excludes_evaluator_and_reuses_shared_pool(tmp_path, monkeypatch):
    source, paths = imported(tmp_path)
    original_open = Path.open
    def guarded(path, *args, **kw):
        if source in path.parents:
            assert path.name not in {'targets.jsonl', 'eval.json', 'split-lock.json'}
            assert 'private' not in path.relative_to(source).parts
        return original_open(path, *args, **kw)
    monkeypatch.setattr(Path, 'open', guarded)
    outputs = [prepare_case(source, eid, tmp_path / 'visible') for eid in paths['ids'][:2]]
    assert outputs[0]['shared_cohort'] == outputs[1]['shared_cohort']
    assert len(list((tmp_path / 'visible/shared').iterdir())) == 1
    for eid, output in zip(paths['ids'], outputs):
        inputs = Path(output['inputs_directory'])
        assert set(p.name for p in inputs.iterdir()) == {
            'dataset.json', 'episodes.jsonl', 'instructions.txt', 'target.json', 'input-files.json'}
        assert json.loads((inputs / 'target.json').read_text())['id'] == eid
        from ama.research.config import ResearchConfig
        from ama.research.context import ResearchContextProvider
        cfg = ResearchConfig.load(output['research_config'])
        provider = ResearchContextProvider(eid, inputs, cfg.inputs)
        provider.release(load_dataset(inputs).episodes[0].turns[0])
        staged = tmp_path / ('staged-' + eid)
        provider.materialize(staged)
        assert json.loads((staged / 'cohort/target.json').read_text())['id'] == eid
        rows = [json.loads(x) for x in (staged / 'cohort/cohort.jsonl').read_text().splitlines()]
        assert all(r['id'] not in paths['ids'][:85] for r in rows)
        assert len(rows) == 5


def test_export_rejects_contamination_even_if_hash_updated(tmp_path):
    source, p = imported(tmp_path)
    target = source / ('research/targets/' + p['ids'][0] + '.json')
    data = json.loads(target.read_text()); data['endpoint'] = {'outcome_730d': 1}
    target.write_text(json.dumps(data))
    lock_path = source / 'data-lock.json'; lock = json.loads(lock_path.read_text())
    lock['files'][str(target.relative_to(source))] = _sha(target)
    lock_path.write_text(json.dumps(lock))
    with pytest.raises(ValueError, match='unexpected predictor'):
        prepare_case(source, p['ids'][0], tmp_path / 'visible')


def test_fixed_weights_missing_and_zero_support(tmp_path):
    source, p = imported(tmp_path)
    ds = load_dataset(source, with_targets=True)
    ds.episodes = [ds.episode(p['ids'][0]), ds.episode(p['ids'][2])]
    ds.eval_config.rules['censoring_steps'] = [[50, .5]]
    decisions = {eid: [{'turn_id': 't1', 'decision': {'answer': {'risk_730d': .25}}}]
                 for eid in [p['ids'][0], p['ids'][2]]}
    result = score_hcc(ds, decisions)
    assert result['aggregate']['audit_ipcw_brier'] == pytest.approx((2 * .75**2 + 2 * .25**2) / 2)
    assert {r['weight'] for r in result['per_episode'].values()} == {2}
    assert score_hcc(ds, {})['aggregate']['audit_ipcw_brier'] is None
    ds.eval_config.rules['censoring_steps'] = [[50, 0]]
    assert score_hcc(ds, decisions)['aggregate']['unsupported_censoring_weights'] == 2
    assert score_hcc(ds, decisions)['aggregate']['audit_ipcw_brier'] is None


@pytest.mark.parametrize('mutation', [lambda d: d.update(turn_id='later'),
    lambda d: d.update(citations=['invented']), lambda d: d.update(answer={'risk_730d': True}),
    lambda d: d.update(answer={'risk_730d': float('nan')}), lambda d: d.update(extra=1)])
def test_standalone_decision_validation(tmp_path, mutation):
    source, p = imported(tmp_path)
    prepared = prepare_case(source, p['ids'][0], tmp_path / 'visible')
    value = {'turn_id': 't1', 'answer': {'risk_730d': .3}, 'citations': ['research_cohort'], 'reasoning_summary': 'Synthetic.'}
    path = tmp_path / 'decision.json'; path.write_text(json.dumps(value))
    assert validate_decision(prepared['case_directory'], path) == value
    mutation(value); path.write_text(json.dumps(value))
    with pytest.raises(ValueError): validate_decision(prepared['case_directory'], path)


def test_full_regression_preparation(tmp_path):
    from ama.regression.prepare import prepare_bundle
    from ama.regression.layout import load_scope
    source, _ = imported(tmp_path)
    result = prepare_bundle(source=source, nas_root=tmp_path, benchmark='hcc-prognosis', suite='full',
                            source_lock=source / 'full-cohort.lock.json')
    assert result['episodes'] == 85
    assert load_scope(tmp_path, 'hcc-prognosis', 'full').scorer.endswith('audit_v2')
