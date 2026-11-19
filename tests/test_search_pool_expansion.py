"""Offline checks for expanding transport without resampling saved answers."""
import importlib
import json
from pathlib import Path
import types

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'search-depth'))
    return importlib.import_module('run_metrics_v2'),importlib.import_module('expand_search_pool')


def test_expansion_keeps_provider_and_global_slot_endpoints_identical(modules,tmp_path):
    run,revision=modules
    adapted=types.SimpleNamespace(Provider=run.Provider,ReplicaSlots=run.ReplicaSlots,Trace=run.Trace)
    endpoints=[f'http://127.0.0.1:{port}/v1' for port in (*range(8000,8004),*range(28000,28004))]
    revision.install_routing(adapted,endpoints,64,tmp_path)
    pool=adapted.ReplicaSlots(endpoints[:4],32)
    trace=adapted.Trace(tmp_path/'trace')
    cfg={'temperature':1,'chat_template_kwargs':{'enable_thinking':True}}
    provider=adapted.Provider('test',cfg,endpoints[:4],trace,pool=pool)
    assert provider.endpoints==pool.endpoints==endpoints
    assert provider.config==cfg and provider.pool is pool
    assert [next_index(pool) for _ in range(8)]==list(range(8))
    assert pool.gate._initial_value==64
    event=json.loads((tmp_path/'trace/trace.jsonl').read_text())
    assert event['kind']=='execution_routing_revision' and event['max_inflight']==64


def next_index(pool):
    with pool.reserve() as index:return index


def test_saved_job_is_returned_without_constructing_model_provider(modules,tmp_path,monkeypatch):
    run,revision=modules
    job={'metric':'oracle_similarity','depth':2,'case_id':'case-a','repeat':1}
    folder=run.job_folder(tmp_path,job);folder.mkdir(parents=True)
    result={**job,'prediction':'Original diagnosis','f1':.5,'stop':'final_answer'}
    path=folder/'result.json';path.write_text(json.dumps(result))
    path.with_suffix('.sha256').write_text(revision.sha(path)+'\n')
    def fail(*args,**kwargs):raise AssertionError('Completed result must not call a model')
    monkeypatch.setattr(run,'Provider',fail)
    assert run.run_job(tmp_path,job,{},None)==result


def test_preserved_result_checksums_reject_changed_answer(modules,tmp_path):
    _,revision=modules
    q=tmp_path/'run/jobs/metric/depth-1/case/repeat-01/result.json';q.parent.mkdir(parents=True)
    q.write_text('{}');q.with_suffix('.sha256').write_text(revision.sha(q)+'\n')
    assert revision.saved_checksums(tmp_path)=={str(q):revision.sha(q)}
    q.write_text('{"prediction":"changed"}')
    with pytest.raises(ValueError,match='checksum mismatch'):revision.saved_checksums(tmp_path)


def test_duplicate_expanded_endpoints_rejected(modules,tmp_path):
    run,revision=modules
    adapted=types.SimpleNamespace(Provider=run.Provider,ReplicaSlots=run.ReplicaSlots,Trace=run.Trace)
    with pytest.raises(ValueError,match='Distinct endpoints'):
        revision.install_routing(adapted,['http://localhost']*2,64,tmp_path)


def test_auxiliary_work_cannot_use_old_replicas_until_drain(modules):
    _,revision=modules
    endpoints=[str(i) for i in range(8)]
    pool=revision.StagedReplicaSlots(endpoints,endpoints[4:],64)
    assert {next_index(pool) for _ in range(16)}=={4,5,6,7}
    assert all(not pool.snapshot()[str(i)]['enabled'] for i in range(4))
    pool.include_original()
    assert {next_index(pool) for _ in range(32)}==set(range(8))


def test_auxiliary_phase_limits_each_replica_to_eight_requests(modules):
    from contextlib import ExitStack
    _,revision=modules
    pool=revision.StagedReplicaSlots(list('abcdefgh'),list('efgh'),64)
    with ExitStack() as stack:
        indices=[stack.enter_context(pool.reserve()) for _ in range(32)]
        assert all(indices.count(i)==8 for i in range(4,8))
        assert all(pool.snapshot()[c]['active']==8 for c in 'efgh')
    assert all(v['active']==0 for v in pool.snapshot().values())
