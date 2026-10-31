"""Behavioral tests for frozen inputs, privacy boundaries and installed workflows."""
import builtins
from copy import deepcopy
import io
import json
from pathlib import Path
import socket
import subprocess

import pytest

from ama.cli import main
from ama.regression.cli import check, default_site, list_benchmarks
from ama.regression.config import REGISTRY, Site
from ama.regression.inputs import canonical, digest, read_json
from ama.regression.prepare import prepare_bundle


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def make_source(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'artifacts').mkdir()
    (source / 'artifacts/image.png').write_bytes(b'fixture image bytes')
    ids = ['private-case-A', 'private-case-B']
    episodes = [{'id': eid, 'turns': [{'id': 't1', 'observation': 'PRIVATE observation',
        'evidence': [{'id': 'image', 'file': 'artifacts/image.png'}]}]} for eid in ids]
    write_json(source / 'dataset.json', {'schema': 'ama-dataset', 'name': 'fixture', 'splits': {'test': ids}})
    (source / 'episodes.jsonl').write_text(''.join(json.dumps(ep) + '\n' for ep in episodes))
    (source / 'instructions.txt').write_text('Describe the image.')
    (source / 'targets.jsonl').write_text(''.join(json.dumps({'id': eid, 'turns': {
        't1': {'answer': {'caption': 'PRIVATE target'}}}}) + '\n' for eid in ids))
    write_json(source / 'eval.json', {'scorer': 'rocov2', 'rules': {'secret': 'PRIVATE scoring'}})
    source_lock = tmp_path / 'source-lock.json'
    write_json(source_lock, {'schema': 'ama-regression-cohort-v1', 'benchmark': 'rocov2',
                            'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'episode_ids': ids})
    return source, source_lock


def configured_scope(out):
    scope = read_json(out / 'scope.json')
    scope['model'] = {'alias': 'fixture', 'base_url': 'https://no-network.invalid/v1',
                      'model': 'fixture', 'api_key_env': 'NO_KEY_READ', 'vision': True, 'tools': False}
    scope['budget'] = {'max_calls_per_turn': 1, 'request_timeout_seconds': 30.0, 'evidence': 'unmeasured'}
    return scope


@pytest.fixture
def bundle(tmp_path):
    source, source_lock = make_source(tmp_path)
    out = tmp_path / 'bundle'
    result = prepare_bundle(source=source, out=out, benchmark='rocov2', suite='sample', source_lock=source_lock)
    assert result['episodes'] == 2 and result['acceptance'] == 'not_run'
    scope = configured_scope(out)
    config = {'schema': 'ama-regression-site-v1', 'benchmarks': {'rocov2': {'enabled': True, 'sample': scope}}}
    return source, out, config


def row(config, suite='sample'):
    result = check(Site.model_validate(config), suite=suite, names=['rocov2'])
    assert result['stage'] == 'input_preflight' and result['acceptance'] == 'not_run'
    assert result['remote_readiness'] == 'not_checked'
    return result['benchmarks'][0]


@pytest.mark.parametrize('capability', ['vision', 'tools'])
@pytest.mark.parametrize('value,category', [(None, 'model_capability_unverified'),
                                           (False, 'model_capability_missing'),
                                           (True, None)])
def test_unverified_model_capability_cannot_satisfy_requirement(bundle, monkeypatch, capability, value, category):
    from dataclasses import replace
    _, _, config = bundle
    monkeypatch.setitem(REGISTRY, 'rocov2', replace(REGISTRY['rocov2'],
                       vision=capability == 'vision', tools=capability == 'tools'))
    model = config['benchmarks']['rocov2']['sample']['model']
    model.update(vision=None, tools=None)
    model[capability] = value
    result = row(config)
    capability_issues = [issue for issue in result.get('issues', []) if issue.startswith('model_capability_')]
    assert capability_issues == ([category] if category else [])
    if category:
        assert result['status'] == 'blocked'
    if capability == 'vision' and value is True:
        assert result['status'] == 'ready'  # Unneeded tools capability remains unknown.
    options = Site.model_validate(config).benchmarks['rocov2'].sample.model.request_config()
    assert 'vision' not in options and 'tools' not in options


def rewrite_lock(out, config, mutate):
    path = out / 'inputs/input-lock.json'
    lock = read_json(path)
    mutate(lock)
    path.chmod(0o644)
    write_json(path, lock)
    config['benchmarks']['rocov2']['sample']['inputs']['lock_sha256'] = digest(path)


def test_registration_and_explicit_enablement(monkeypatch):
    report = list_benchmarks(default_site())
    assert len(report['benchmarks']) == 6
    assert {r['benchmark'] for r in report['benchmarks'] if r['enabled']} == {'mimic-cdm', 'mimic-cxr', 'pathvqa'}
    cdm = report['benchmarks'][0]
    assert cdm['requires_tools'] and 'laboratory_results' in cdm['tool_names']
    monkeypatch.setitem(REGISTRY, 'new-task', REGISTRY['rocov2'])
    assert not list_benchmarks(default_site())['benchmarks'][-1]['enabled']


def test_check_works_with_entire_evaluation_and_tools_unavailable(bundle, monkeypatch):
    source, out, config = bundle
    # Trap both pathlib and native open, plus traversal: no scoring lock/stat is
    # needed, and no evaluator/tool directory or source may even be traversed.
    protected = [out / 'evaluation', out / 'tools']
    def guard(path):
        if isinstance(path, (str, bytes, Path)):
            p = Path(path).absolute()
            assert not any(p == x or x in p.parents for x in protected), 'hidden resource accessed'
            assert p.name not in {'targets.jsonl', 'eval.json', 'scoring-lock.json'}
    original_builtin, original_io, original_scandir = builtins.open, io.open, __import__('os').scandir
    def guarded_open(path, *args, **kwargs):
        guard(path)
        return original_builtin(path, *args, **kwargs)
    def guarded_io(path, *args, **kwargs):
        guard(path)
        return original_io(path, *args, **kwargs)
    def guarded_scandir(path):
        guard(path)
        return original_scandir(path)
    def forbidden(*a, **kw):
        raise AssertionError('preflight performed network, model, tool, subprocess or dotenv operation')
    monkeypatch.setattr(builtins, 'open', guarded_open)
    monkeypatch.setattr(io, 'open', guarded_io)
    monkeypatch.setattr('os.scandir', guarded_scandir)
    monkeypatch.setattr(socket, 'create_connection', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(subprocess, 'run', forbidden)
    monkeypatch.setattr('ama.model.Model.from_config', forbidden)
    monkeypatch.setattr('ama.model.Model.complete', forbidden)
    monkeypatch.setattr('ama.tools.load_tools', forbidden)
    monkeypatch.setattr('ama.cli._load_dotenv', forbidden)
    assert row(config)['status'] == 'ready'
    config_path = out / 'site.json'
    write_json(config_path, config)
    assert main(['regression', 'check', '--config', str(config_path)]) == 0
    # Remove every evaluation file; input preflight still succeeds.
    # This deletion occurs outside the checked path and doesn't weaken the trap.


def test_missing_evaluation_is_not_read_or_misreported(bundle):
    _, out, config = bundle
    import shutil
    shutil.rmtree(out / 'evaluation')
    result = row(config)
    assert result['status'] == 'ready' and result['evaluation_status'] == 'not_checked'


@pytest.mark.parametrize('name', ['dataset.json', 'episodes.jsonl', 'instructions.txt', 'artifacts/image.png'])
def test_input_byte_drift_blocks(bundle, name):
    _, out, config = bundle
    p = (bundle[0] / name) if name.startswith('artifacts/') else out / 'inputs' / name
    p.chmod(0o644)
    with p.open('ab') as stream:
        stream.write(b'\nchanged')
    assert row(config)['status'] == 'blocked'


@pytest.mark.parametrize('field,value', [('benchmark', 'pathvqa'), ('suite', 'full'),
    ('version', 'other'), ('scorer', 'unscored'), ('episode_ids', ['private-case-B', 'private-case-A']),
    ('expected_turns', {'private-case-A': ['missing'], 'private-case-B': ['t1']})])
def test_lock_scope_and_order_binding(bundle, field, value):
    _, out, config = bundle
    rewrite_lock(out, config, lambda lock: lock.update({field: value}))
    assert row(config)['status'] == 'blocked'


@pytest.mark.parametrize('attack', ['../evaluation/targets.jsonl', 'eval.json', 'artifacts/../targets.jsonl',
    'artifacts/eval.json', '/private/targets.jsonl', 'artifacts/x.bmp', 'artifacts/x.tiff'])
def test_malicious_lock_cannot_hash_evaluator_or_unsupported_file(bundle, attack, monkeypatch):
    _, out, config = bundle
    rewrite_lock(out, config, lambda lock: lock['artifact_files'].update({attack: '0' * 64}))
    original = Path.open
    def guarded(p, *a, **kw):
        assert p.name not in {'targets.jsonl', 'eval.json'}
        return original(p, *a, **kw)
    monkeypatch.setattr(Path, 'open', guarded)
    assert row(config)['status'] == 'blocked'


@pytest.mark.parametrize('mode', ['symlink', 'extra_target', 'extra_tool', 'extra_image', 'symlink_directory'])
def test_inputs_mount_contains_only_allowed_resources(bundle, mode, monkeypatch):
    source, out, config = bundle
    image = source / 'artifacts/image.png'
    if mode == 'symlink':
        image.unlink()
        image.symlink_to(source / 'targets.jsonl')
    elif mode == 'symlink_directory':
        (out / 'inputs/artifacts').symlink_to(source / 'artifacts', target_is_directory=True)
    elif mode == 'extra_target':
        (out / 'inputs/targets.jsonl').write_text('sensitive')
    elif mode == 'extra_tool':
        (out / 'inputs/cases.jsonl').write_text('sensitive')
    else:
        (out / 'inputs/artifacts').mkdir()
        (out / 'inputs/artifacts/extra.png').write_bytes(b'extra')
    original = Path.open
    def guarded(p, *a, **kw):
        assert p.name not in {'targets.jsonl', 'eval.json', 'cases.jsonl'}
        return original(p, *a, **kw)
    monkeypatch.setattr(Path, 'open', guarded)
    assert row(config)['status'] == 'blocked'


@pytest.mark.parametrize('kind', ['duplicate_episode', 'duplicate_turn', 'missing_turn', 'duplicate_split', 'missing_split_id'])
def test_invalid_structure_cannot_be_relocked_into_success(bundle, kind):
    _, out, config = bundle
    p = out / 'inputs/episodes.jsonl'
    episodes = [json.loads(x) for x in p.read_text().splitlines()]
    if kind == 'duplicate_episode':
        episodes.append(episodes[0])
    elif kind == 'duplicate_turn':
        episodes[0]['turns'].append(episodes[0]['turns'][0])
    elif kind == 'missing_turn':
        episodes[0]['turns'] = []
    else:
        info_path = out / 'inputs/dataset.json'
        info = read_json(info_path)
        info['splits']['sample'].append('private-case-A' if kind == 'duplicate_split' else 'missing-id')
        info_path.chmod(0o644)
        write_json(info_path, info)
    p.chmod(0o644)
    p.write_text(''.join(json.dumps(x) + '\n' for x in episodes))
    rewrite_lock(out, config, lambda lock: lock['files'].update({
        'episodes.jsonl': digest(p), 'dataset.json': digest(out / 'inputs/dataset.json')}))
    assert row(config)['status'] == 'blocked'


def test_disabled_scope_does_no_filesystem_access(bundle, monkeypatch):
    _, _, config = bundle
    config['benchmarks']['rocov2']['enabled'] = False
    site = Site.model_validate(config)
    def forbidden(*a, **kw):
        raise AssertionError('disabled benchmark touched a resource')
    monkeypatch.setattr(Path, 'open', forbidden)
    result = check(site)
    assert result['summary'] == {'ready': 0, 'blocked': 0, 'disabled': len(REGISTRY)}


def test_missing_suite_does_not_fallback(bundle):
    _, _, config = bundle
    assert row(config, 'full')['category'] == 'scope_not_configured'


@pytest.mark.parametrize('mutation', [
    lambda c: c['benchmarks'].update({'unknown': {'enabled': True}}),
    lambda c: c['benchmarks']['rocov2'].update(enabled='false'),
    lambda c: c['benchmarks']['rocov2']['sample'].update(scorer='unknown'),
    lambda c: c['benchmarks']['rocov2']['sample']['budget'].update(max_calls_per_turn=True),
    lambda c: c['benchmarks']['rocov2']['sample']['budget'].update(request_timeout_seconds=-1),
    lambda c: c['benchmarks']['rocov2']['sample']['model'].update(api_key='PRIVATE-SECRET'),
    lambda c: c['benchmarks']['rocov2']['sample']['model'].update(api_key_env='literal key with spaces'),
    lambda c: c['benchmarks']['rocov2']['sample']['model'].update(base_url='https://user:secret@model.invalid/v1'),
])
def test_invalid_config_is_redacted(bundle, mutation, capsys):
    _, out, config = bundle
    mutation(config)
    p = out / 'PRIVATE-PATH-site.json'
    write_json(p, config)
    assert main(['regression', 'check', '--config', str(p)]) == 2
    output = capsys.readouterr().out
    assert json.loads(output)['category'] == 'config_invalid'
    assert 'PRIVATE' not in output and 'secret' not in output


def test_static_capabilities_and_missing_configuration(bundle):
    _, _, config = bundle
    scope = config['benchmarks']['rocov2']['sample']
    scope['model']['vision'] = False
    assert row(config)['category'] == 'model_capability_missing'
    scope['model'] = scope['budget'] = None
    result = row(config)
    assert result['input_status'] == 'verified' and result['status'] == 'blocked'
    assert result['issues'] == ['model_not_configured', 'budget_not_configured']


def test_cli_argument_errors_and_missing_config_are_safe(capsys, tmp_path):
    for args in [ ['--suite', 'PRIVATE-SUITE'], ['--benchmark', 'PRIVATE-ID'],
                  ['--config', str(tmp_path / 'PRIVATE-MISSING')]]:
        assert main(['regression', 'check', *args]) == 2
        assert 'PRIVATE' not in capsys.readouterr().out


def test_prepare_no_overwrite_or_source_mutation(bundle):
    source, out, config = bundle
    before = {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    assert not (out / 'inputs/artifacts').exists()
    assert not (out / 'evaluation/targets.jsonl').exists()
    assert not (out / 'evaluation/eval.json').exists()
    assert config['benchmarks']['rocov2']['sample']['inputs']['artifact_root'] == str(source / 'artifacts')
    with pytest.raises(ValueError, match='output_exists'):
        prepare_bundle(source=source, out=out, benchmark='rocov2', suite='sample', source_lock=source.parent/'source-lock.json')
    assert before == {p.name: digest(p) for p in source.iterdir() if p.is_file()}
    assert all(p.suffix not in {'.png', '.jpg'} and not p.is_symlink() for p in out.rglob('*'))


@pytest.mark.parametrize('failure', [OSError('PRIVATE-FAILURE'), KeyboardInterrupt()])
def test_prepare_failure_or_cancel_has_no_completed_output(tmp_path, monkeypatch, failure):
    source, lock = make_source(tmp_path)
    out = tmp_path / 'bundle'
    def fail(*a, **kw):
        raise failure
    monkeypatch.setattr('ama.regression.prepare.write_rows', fail)
    with pytest.raises(type(failure)):
        prepare_bundle(source=source, out=out, benchmark='rocov2', suite='sample', source_lock=lock)
    assert not out.exists()


def test_prepare_cli_redacts_failure_and_does_not_run_models(tmp_path, capsys, monkeypatch):
    source, lock = make_source(tmp_path)
    def forbidden(*a, **kw):
        raise AssertionError('model or network during preparation')
    monkeypatch.setattr('ama.model.Model.complete', forbidden)
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    assert main(['regression', 'prepare', '--source', str(source), '--out', str(tmp_path/'bundle'),
                 '--source-lock', str(lock), '--benchmark', 'rocov2', '--suite', 'sample']) == 0
    output = capsys.readouterr().out
    assert 'PRIVATE' not in output and 'private-case' not in output
    assert 'source' not in output


def test_model_options_preserve_existing_harness_parameters(bundle):
    _, _, config = bundle
    model = config['benchmarks']['rocov2']['sample']['model']
    model.update(chat_template_kwargs={'enable_thinking': False, 'nested': [None, {'value': 3}]},
                 tool_call_parser='antangel', max_tokens=8192, temperature=0.2)
    parsed = Site.model_validate(config).benchmarks['rocov2'].sample.model
    options = parsed.request_config()
    assert options['chat_template_kwargs'] == model['chat_template_kwargs']
    assert options['tool_call_parser'] == 'antangel' and options['max_tokens'] == 8192
    assert set(options) == {'base_url', 'model', 'api_key_env', 'temperature', 'max_tokens',
                            'chat_template_kwargs', 'tool_call_parser'}
    json.dumps(options, allow_nan=False)


@pytest.mark.parametrize('value', [{'x': {1, 2}}, {'x': float('nan')}, {'x': object()}])
def test_template_kwargs_must_be_json(bundle, value):
    _, _, config = bundle
    config['benchmarks']['rocov2']['sample']['model']['chat_template_kwargs'] = value
    with pytest.raises(ValueError):
        Site.model_validate(config)


def cdm_source(tmp_path):
    from ama.importers.mimic_cdm import PATHOLOGIES
    from ama.importers.mimic_cdm_benchmark import INSTRUCTIONS, VARIANTS
    source = tmp_path / 'mimic_cdm_open_interactive'
    source.mkdir()
    ids = [f'synthetic-{i:03}' for i in range(100)]
    write_json(source/'dataset.json', {'schema': 'ama-dataset', 'name': source.name, 'splits': {'all': ids}})
    episodes = [{'id': eid, 'turns': [{'id': 't1', 'evidence': [{'id': 'hpi', 'text': 'synthetic HPI'}]}]} for eid in ids]
    (source/'episodes.jsonl').write_text(''.join(json.dumps(ep)+'\n' for ep in episodes))
    (source/'targets.jsonl').write_text(''.join(json.dumps({'id': eid, 'turns': {'t1': {
        'answer': {'diagnosis': PATHOLOGIES[i // 25]}}}})+'\n' for i,eid in enumerate(ids)))
    (source/'cases.jsonl').write_text(''.join(json.dumps({'hadm_id': eid, 'hpi': 'synthetic HPI', 'labs': []})+'\n' for eid in ids))
    (source/'instructions.txt').write_text(INSTRUCTIONS['interactive'])
    write_json(source/'eval.json', {'scorer': 'mimic_cdm_open'})
    write_json(source/'tool_data_files.json', ['cases.jsonl', 'lab_mapping.json'])
    write_json(source/'lab_mapping.json', [])
    lock = tmp_path/'benchmark.json'
    write_json(lock, {'protocol': 'mimic_cdm_open_v1', 'sampling': 'balanced_random', 'seed': 42,
                     'per_class': 25, 'excluded_admissions': 0, 'variants': list(VARIANTS), 'episode_ids': ids})
    return source,lock


def test_cdm_requires_external_original_identity(tmp_path):
    source,lock = cdm_source(tmp_path)
    with pytest.raises(ValueError, match='original_cohort_identity_required'):
        prepare_bundle(source=source,out=tmp_path/'bundle',benchmark='mimic-cdm',suite='sample',source_lock=lock)


@pytest.mark.parametrize('field,value', [('seed',43), ('excluded_admissions',100),
    ('variants',['interactive']), ('per_class',24), ('sampling','explicit_ids')])
def test_cdm_rejects_other_balanced_or_confirmation_protocol(tmp_path,field,value):
    source,lock=cdm_source(tmp_path)
    value_lock=read_json(lock);value_lock[field]=value;write_json(lock,value_lock)
    with pytest.raises(ValueError, match='source_scope_invalid'):
        prepare_bundle(source=source,out=tmp_path/'bundle',benchmark='mimic-cdm',suite='sample',
                       source_lock=lock,trusted_source_sha256=digest(lock))


@pytest.mark.parametrize('attack', ['missing_case','wrong_hpi','other_pathology'])
def test_cdm_tool_and_exact_pathology_alignment(tmp_path,attack):
    source,lock=cdm_source(tmp_path)
    if attack == 'other_pathology':
        p=source/'targets.jsonl';p.write_text(p.read_text().replace('appendicitis','other-disease'))
    else:
        p=source/'cases.jsonl';rows=p.read_text().splitlines()
        if attack=='missing_case': rows.pop()
        else: rows[0]=rows[0].replace('synthetic HPI','wrong HPI')
        p.write_text('\n'.join(rows)+'\n')
    with pytest.raises(ValueError):
        prepare_bundle(source=source,out=tmp_path/'bundle',benchmark='mimic-cdm',suite='sample',
                       source_lock=lock,trusted_source_sha256=digest(lock))


def test_cdm_synthetic_contract_prepares_and_describes_tools(tmp_path):
    source,lock=cdm_source(tmp_path)
    out=tmp_path/'bundle'
    result=prepare_bundle(source=source,out=out,benchmark='mimic-cdm',suite='sample',source_lock=lock,
                          trusted_source_sha256=digest(lock))
    assert result['episodes']==100
    scope=configured_scope(out)
    scope['model']['tools']=True
    config={'schema':'ama-regression-site-v1','benchmarks':{'mimic-cdm':{
        'enabled':True,'view':'interactive','sample':scope}}}
    assert check(Site.model_validate(config),names=['mimic-cdm'])['benchmarks'][0]['status']=='ready'
    assert read_json(out/'tools/tool-data.json')['status']=='prepared'


def test_only_selected_nas_images_are_opened(bundle, monkeypatch):
    source, out, config = bundle
    (source/'artifacts/unselected.png').write_bytes(b'unselected')
    original=Path.open
    def guard(p,*a,**kw):
        assert p.name!='unselected.png'
        return original(p,*a,**kw)
    monkeypatch.setattr(Path,'open',guard)
    result=row(config)
    assert result['status']=='ready' and result['unique_images']==1


@pytest.mark.parametrize('root_name', ['source', 'evaluation'])
def test_whole_dataset_or_evaluation_cannot_be_an_artifact_root(bundle,root_name):
    source,out,config=bundle
    config['benchmarks']['rocov2']['sample']['inputs']['artifact_root']=str(source if root_name=='source' else out/'evaluation')
    assert row(config)['category']=='artifact_root_invalid'


def test_prepare_never_copies_or_links_source_data(tmp_path,monkeypatch):
    source,lock=make_source(tmp_path)
    original=Path.open
    def guard(p,mode='r',*a,**kw):
        if source == p or source in p.parents:
            assert not any(x in mode for x in 'wax+'), 'source data was modified'
        return original(p,mode,*a,**kw)
    def forbidden(*a,**kw):
        raise AssertionError('source data was copied or linked')
    monkeypatch.setattr(Path,'open',guard)
    monkeypatch.setattr('shutil.copyfile',forbidden)
    monkeypatch.setattr('os.link',forbidden)
    monkeypatch.setattr('os.symlink',forbidden)
    result=prepare_bundle(source=source,out=tmp_path/'bundle',benchmark='rocov2',suite='sample',source_lock=lock)
    assert result['storage_mode']=='nas_readonly_reference'


def test_reconstructed_cdm_has_distinct_version_and_required_provenance(tmp_path):
    from ama.regression.config import CDM_RECONSTRUCTED_VERSION
    source,lock=cdm_source(tmp_path)
    value=read_json(lock)
    value.update(identity_status='reconstructed-from-current-source',version=CDM_RECONSTRUCTED_VERSION)
    write_json(lock,value)
    with pytest.raises(ValueError,match='reconstructed_provenance_required'):
        prepare_bundle(source=source,out=tmp_path/'rejected',benchmark='mimic-cdm',suite='sample',
                       source_lock=lock,trusted_source_sha256=digest(lock))
    value['reconstruction']={'source_sha256':'0'*64,'script':'run_mimic_ext.sh','historical_match':False}
    write_json(lock,value)
    out=tmp_path/'accepted'
    prepare_bundle(source=source,out=out,benchmark='mimic-cdm',suite='sample',
                   source_lock=lock,trusted_source_sha256=digest(lock))
    scope=configured_scope(out);scope['model']['tools']=True
    assert scope['version']==CDM_RECONSTRUCTED_VERSION
    config={'schema':'ama-regression-site-v1','benchmarks':{'mimic-cdm':{
        'enabled':True,'view':'interactive','sample':scope}}}
    assert Site.model_validate(config).benchmarks['mimic-cdm'].sample.version==CDM_RECONSTRUCTED_VERSION
