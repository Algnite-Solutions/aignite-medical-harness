"""Priority completion must precede any new dispatch of secondary metrics."""
import importlib.util
import json
from pathlib import Path


spec = importlib.util.spec_from_file_location('priority_dispatch_tested', Path(__file__).resolve().parents[1] / 'scripts/medthink_priority_dispatch.py')
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def jobs():
    return [{'metric': m, 'depth': d, 'case_id': f'medthink-test-{c:06d}', 'repeat': 1}
            for m in ['oracle_similarity', 'semantic_concentration', 'evidence_sufficiency']
            for d in [1, 2, 3] for c in [1, 2]]


def test_priority_interleaves_depths_and_blocks_other_metrics_until_last_completion():
    all_jobs = jobs()
    pending = P.select_pending(all_jobs, {}, ['semantic_concentration'])
    assert len(pending) == 6
    assert {(j['metric']) for j in pending} == {'semantic_concentration'}
    assert [(j['case_id'], j['depth']) for j in pending[:3]] == [('medthink-test-000001', d) for d in [1, 2, 3]]
    completed = {P.key(j): object() for j in pending[:-1]}
    assert P.select_pending(all_jobs, completed, ['semantic_concentration']) == pending[-1:]
    completed[P.key(pending[-1])] = object()
    assert len(P.select_pending(all_jobs, completed, ['semantic_concentration'])) == 12
    assert all(j['metric'] != 'semantic_concentration' for j in P.select_pending(all_jobs, completed, ['semantic_concentration']))


def test_only_explicit_operational_stops_are_retryable_not_normal_scientific_failures():
    assert P.operational_interruption({'stop': 'request_budget', 'error': 'Search stopped by user'})
    assert not P.operational_interruption({'stop': 'request_budget', 'error': 'Maximum API budget exhausted'})
    assert not P.operational_interruption({'stop': 'no_viable_branches', 'error': None})
    assert not P.operational_interruption({'stop': 'final_answer', 'prediction': 'Search stopped by user'})


def test_completed_results_are_never_returned_by_priority_selector():
    all_jobs = jobs()
    done = {P.key(all_jobs[6]): {'f1': 0}}
    pending = P.select_pending(all_jobs, done, ['semantic_concentration'])
    assert all(P.key(j) not in done for j in pending)
    assert len(pending) == 5


def test_dependency_failure_is_not_a_scientific_no_viable_branch_result(tmp_path):
    folder = tmp_path / 'jobs' / 'attempt-01'
    folder.mkdir(parents=True)
    result = {'stop': 'no_viable_branches', 'attempt_path': 'jobs/attempt-01'}
    trace = folder / 'trace.jsonl'
    trace.write_text(json.dumps({'kind': 'branch_error', 'error': 'ModelError: model connection failed: no healthy replica after bounded recovery wait'}) + '\n')
    assert P.infrastructure_failure(result, tmp_path)
    assert not P.infrastructure_failure({**result, 'stop': 'final_answer'}, tmp_path)
    trace.write_text(json.dumps({'kind': 'metric_evaluation', 'usable': False, 'samples': [
        {'error': 'ModelError: model connection failed: no healthy replica after bounded recovery wait'}]}) + '\n')
    assert P.infrastructure_failure(result, tmp_path)
    trace.write_text(json.dumps({'kind': 'metric_evaluation', 'usable': False, 'samples': [
        {'error': 'Semantic evaluator failed: URLError: Connection refused'}]}) + '\n')
    assert P.infrastructure_failure(result, tmp_path)
    trace.write_text(json.dumps({'kind': 'metric_evaluation', 'usable': False, 'samples': [
        {'error': 'Missing answer body; reasoning alone is not an answer'}]}) + '\n')
    assert not P.infrastructure_failure(result, tmp_path)


def test_no_models_or_embedding_means_dispatch_gate_closed(monkeypatch):
    class Pool:
        def __init__(self, enabled): self.enabled = enabled
        def snapshot(self): return {'local': {'enabled': self.enabled}}
    assert not P.dependencies_ready(Pool(False), {'embed_url': 'http://127.0.0.1:8100/v1/embeddings'})
    class Opener:
        def open(self, *args, **kwargs): raise OSError('Connection refused')
    monkeypatch.setattr(P.urllib.request, 'build_opener', lambda *args: Opener())
    assert not P.dependencies_ready(Pool(True), {'embed_url': 'http://127.0.0.1:8100/v1/embeddings'})
