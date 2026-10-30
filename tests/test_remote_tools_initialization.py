"""Trusted tool identities, explicit derived SQLite initialization and read-only readiness."""
import json
from pathlib import Path

import pytest

from ama.remote_tools.cli import main
from ama.remote_tools.data import InitConfig, RegisteredData, initialize
from ama.remote_tools.protocol import RemoteError
from ama.regression.inputs import digest, read_json
from ama.regression.prepare import prepare_bundle
from test_regression import cdm_source


def prepared(tmp_path,extra_case=False):
    source,cohort=cdm_source(tmp_path)
    p=source/'cases.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
    for row in rows:
        row.update(pe='synthetic PE',microbiology=[],imaging=[])
        if extra_case:row['targets']={'diagnosis':'MUST NOT ENTER DATABASE'}
    p.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    bundle=tmp_path/'bundle'
    prepare_bundle(source=source,out=bundle,benchmark='mimic-cdm',suite='sample',source_lock=cohort,
                   trusted_source_sha256=digest(cohort))
    config=InitConfig.model_validate({'schema':'ama-tools-init-v1','input_directory':str(bundle/'inputs'),
        'input_lock_sha256':digest(bundle/'inputs/input-lock.json'),'source_lock_sha256':digest(cohort),
        'tool_source':str(source),'tool_lock_sha256':digest(bundle/'tools/tool-data.json'),
        'data_version':'synthetic-open100-tools-v1','output_directory':str(tmp_path/'tool-data')})
    return source,bundle,config


def test_explicit_initialize_never_reads_targets_and_startup_never_reads_or_rebuilds_source(tmp_path,monkeypatch):
    source,bundle,config=prepared(tmp_path)
    original=Path.open
    def no_answers(path,*a,**kw):
        assert path.name not in {'targets.jsonl','eval.json','scoring-lock.json'}
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'open',no_answers)
    result=initialize(config)
    assert result['status']=='prepared' and result['episodes']==100 and result['acceptance']=='not_run'
    directory=Path(config.output_directory)
    before={p.name:digest(p) for p in directory.iterdir()}
    source.rename(tmp_path/'offline-source')
    loaded=RegisteredData(directory,result['registration_sha256'])
    assert loaded.registration.adapter=='mimic-cdm'
    assert {s.name for s in loaded.specs}=={'physical_examination','laboratory_results','microbiology','list_imaging','imaging'}
    assert before=={p.name:digest(p) for p in directory.iterdir()}
    assert set(loaded.case('synthetic-000'))=={'hadm_id','hpi','pe','labs','microbiology','imaging'}
    with loaded.connect() as connection:
        assert connection.execute("SELECT count(*) FROM cases").fetchone()[0]==100
    with pytest.raises(Exception):connection.execute('SELECT 1')  # the context actually closes, not only commits
    with pytest.raises(ValueError,match='output_exists'):initialize(config)


@pytest.mark.parametrize('name', ['cases.jsonl','lab_mapping.json'])
def test_unchanged_hpi_cannot_hide_changed_tool_bytes(tmp_path,name):
    source,_,config=prepared(tmp_path)
    p=source/name
    if name=='cases.jsonl':p.write_text(p.read_text().replace('synthetic PE','changed PE'))
    else:p.write_text('[{"itemid":"changed"}]')
    with pytest.raises(RemoteError,match='tool_identity_mismatch'):initialize(config)
    assert not Path(config.output_directory).exists()


@pytest.mark.parametrize('name', ['cases.jsonl','lab_mapping.json'])
def test_tool_source_symlink_is_rejected_before_it_can_read_targets(tmp_path,monkeypatch,name):
    source,_,config=prepared(tmp_path)
    path=source/name;path.unlink();path.symlink_to(source/'targets.jsonl')
    original=Path.open
    def guard(p,*a,**kw):
        assert p.name not in {'targets.jsonl',name}
        return original(p,*a,**kw)
    monkeypatch.setattr(Path,'open',guard)
    with pytest.raises(ValueError):initialize(config)
    assert not Path(config.output_directory).exists()


def test_explicitly_pinned_source_with_evaluator_fields_is_still_invalid(tmp_path):
    _,_,config=prepared(tmp_path,extra_case=True)
    with pytest.raises(RemoteError,match='case_data_invalid'):initialize(config)
    assert not Path(config.output_directory).exists()


def test_tool_lock_is_bound_to_both_input_and_original_cohort(tmp_path):
    _,bundle,config=prepared(tmp_path)
    lock=bundle/'tools/tool-data.json';lock.chmod(0o644)
    value=read_json(lock);value['input_lock_sha256']='0'*64;lock.write_text(json.dumps(value))
    config=config.model_copy(update={'tool_lock_sha256':digest(lock)})
    with pytest.raises(RemoteError,match='tool_identity_mismatch'):initialize(config)


@pytest.mark.parametrize('name', ['data.sqlite3','registration.json'])
def test_registration_or_database_drift_blocks_startup_without_repair(tmp_path,name):
    _,_,config=prepared(tmp_path);result=initialize(config)
    p=Path(config.output_directory)/name;p.chmod(0o644)
    p.write_bytes(p.read_bytes()+b'changed')
    changed=p.read_bytes()
    with pytest.raises(ValueError):RegisteredData(config.output_directory,result['registration_sha256'])
    assert p.read_bytes()==changed


def test_initialization_failure_cleans_partial_output(tmp_path,monkeypatch):
    _,_,config=prepared(tmp_path)
    def fail(*a,**kw):raise KeyboardInterrupt()
    monkeypatch.setattr('ama.remote_tools.data._write_store',fail)
    with pytest.raises(KeyboardInterrupt):initialize(config)
    assert not Path(config.output_directory).exists()


def test_cli_missing_or_invalid_data_is_redacted(tmp_path,capsys):
    p=tmp_path/'PRIVATE-site.json';p.write_text('{"token":"PRIVATE-SECRET"}')
    assert main(['check','--config',str(p)])==2
    output=capsys.readouterr().out
    assert 'PRIVATE' not in output and 'SECRET' not in output


@pytest.mark.parametrize('code,accepted', [('',True),('synthetic-code',False)])
def test_source_empty_mapping_descriptions_follow_established_adapter(tmp_path,code,accepted):
    from ama.importers.mimic_cdm import LAB_COLUMNS
    from ama.regression.inputs import canonical
    source,bundle,config=prepared(tmp_path)
    mapping=[{key:('first' if key=='label' else code if key=='itemid' else '') for key in LAB_COLUMNS},
             {key:('second' if key=='label' else code if key=='itemid' else '') for key in LAB_COLUMNS}]
    path=source/'lab_mapping.json';path.write_text(json.dumps(mapping))
    tool=bundle/'tools/tool-data.json';tool.chmod(0o644);lock=read_json(tool)
    lock['files']['lab_mapping.json']=digest(path);lock['data_sha256']=canonical(lock['files']);tool.write_text(json.dumps(lock))
    config=config.model_copy(update={'tool_lock_sha256':digest(tool)})
    if accepted:
        result=initialize(config)
        loaded=RegisteredData(config.output_directory,result['registration_sha256'])
        assert loaded.mapping()==mapping
    else:
        with pytest.raises(RemoteError,match='case_data_invalid'):initialize(config)
