"""Capacity and outage gating tests without any model/network calls."""
from contextlib import ExitStack
import importlib
from pathlib import Path
import threading,time
import pytest


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'search-depth'))
    return importlib.import_module('accelerate_search_dispatch')


def entries(n=8):
    return [{'url':f'http://localhost:{8000+i}/v1','physical_id':f'gpu-{i}','enabled':True,'capacity':16} for i in range(n)]


def test_full_eight_replica_capacity_is_128(runtime):
    pool=runtime.AvailableReplicaPool(entries())
    for i in range(8):pool.health(i,True,'ready')
    with ExitStack() as stack:
        ids=[stack.enter_context(pool.reserve()) for _ in range(128)]
        assert all(ids.count(i)==16 for i in range(8))
    assert sum(v['active'] for v in pool.snapshot().values())==0


def test_offline_replica_receives_no_new_requests(runtime):
    pool=runtime.AvailableReplicaPool(entries(2));pool.health(0,True,'ready');pool.health(1,True,'ready')
    pool.failure(pool.endpoints[0],'transport disconnected')
    with pool.reserve() as i:assert i==1


def test_total_outage_waits_and_recovers_without_consuming_model_retry(runtime):
    pool=runtime.AvailableReplicaPool(entries(1));completed=[]
    def run():
        with pool.reserve() as i:completed.append(i)
    thread=threading.Thread(target=run,daemon=True);thread.start()
    time.sleep(.03);assert completed==[] and pool.snapshot()[pool.endpoints[0]]['requests']==0
    pool.health(0,True,'ready');thread.join(timeout=2)
    assert completed==[0]


def test_legacy_requests_are_reserved_before_new_capacity(runtime):
    e=entries(1);pool=runtime.AvailableReplicaPool(e);pool.health(0,True,'ready');pool.update(e,{'gpu-0':5})
    with ExitStack() as stack:
        for _ in range(11):stack.enter_context(pool.reserve())
        assert pool.snapshot()[e[0]['url']]['active']==11
        assert pool.snapshot()[e[0]['url']]['legacy_reserved']==5


def test_aliases_cannot_double_count_one_physical_replica(runtime):
    e=entries(2);e[1]['physical_id']=e[0]['physical_id']
    with pytest.raises(ValueError,match='Duplicate physical'):runtime.AvailableReplicaPool(e)


def test_runtime_enables_validated_auxiliary_replicas_without_restart(runtime):
    e=entries(2);e[1]['enabled']=False;pool=runtime.AvailableReplicaPool(e)
    pool.health(0,True,'ready')
    with pool.reserve() as i:assert i==0
    updated=entries(2);pool.update(updated,{});pool.health(1,True,'ready')
    with ExitStack() as stack:
        ids=[stack.enter_context(pool.reserve()) for _ in range(32)]
        assert ids.count(0)==ids.count(1)==16


def test_twelve_replicas_reserve_old_load_without_double_counting(runtime):
    e=entries(12);pool=runtime.AvailableReplicaPool(e)
    for i in range(12):pool.health(i,True,'ready')
    pool.update(e,{f'gpu-{i}':16 for i in range(8)})
    with ExitStack() as stack:
        ids=[stack.enter_context(pool.reserve()) for _ in range(64)]
        assert set(ids)=={8,9,10,11}
        assert all(ids.count(i)==16 for i in range(8,12))
    pool.update(e,{})
    with ExitStack() as stack:
        ids=[stack.enter_context(pool.reserve()) for _ in range(192)]
        assert all(ids.count(i)==16 for i in range(12))


def test_handoff_excludes_every_completed_and_inflight_job(runtime):
    jobs=[{'metric':'m','depth':1,'case_id':str(i),'repeat':1} for i in range(6)]
    pending=runtime.partition_pending(jobs,{runtime.key(jobs[2]),runtime.key(jobs[3])},
        lambda job:job['case_id'] in {'0','1'})
    assert pending==jobs[4:]
    with pytest.raises(ValueError,match='Duplicate experiment job'):
        runtime.partition_pending(jobs+jobs[:1],set(),lambda _:False)


def test_last_job_waits_for_previous_writer_before_final_hooks(runtime):
    check=runtime.legacy_barrier_allows_dispatch
    assert check(3,5,[object()],True)
    assert not check(4,5,[object()],True)
    assert check(4,5,[],True)
    assert check(4,5,[object()],False)
