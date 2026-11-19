"""Offline tests for answer-based metrics and block-end search; no live services."""
import copy
import importlib
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
import urllib.request

import pytest

DIRECTORY = Path(__file__).resolve().parents[1] / 'search-depth'


@pytest.fixture
def modules(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No network allowed in search v2 tests')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)
    monkeypatch.setattr(urllib.request, 'urlopen', forbidden)
    monkeypatch.syspath_prepend(str(DIRECTORY))
    return SimpleNamespace(metrics=importlib.import_module('metrics_v2'),
                           core=importlib.import_module('block_search_v2'),
                           run=importlib.import_module('run_metrics_v2'))


def test_concentration_accepts_a_more_confident_answer_reversal(modules):
    m = modules.metrics
    before = m.aggregate_samples(m.METRICS[0], [m.Sample('C')] * 95 + [m.Sample('D')] * 5)
    after = m.aggregate_samples(m.METRICS[0], [m.Sample('D')] * 98 + [m.Sample('C')] * 2)
    assert before['score'] == .95
    assert after['score'] == .98
    assert before['dominant_answer'] == 'c' and after['dominant_answer'] == 'd'


def test_flat_answer_distribution_scores_lower(modules):
    m = modules.metrics
    flat = m.aggregate_samples(m.METRICS[0], [m.Sample(x) for x in 'ABCD'])
    sharp = m.aggregate_samples(m.METRICS[0], [m.Sample('D')] * 4)
    assert flat['score'] == .25 and sharp['score'] == 1
    assert flat['entropy_bits_given_valid'] == 2


def test_answer_normalization_does_not_use_medical_synonyms(modules):
    m = modules.metrics
    assert m.normalize_answer(' Ｃrohn’s  Disease! ') == 'crohn s disease'
    scored = m.aggregate_samples(m.METRICS[0], [m.Sample('TB'), m.Sample('Tuberculosis')])
    assert scored['score'] == .5


@pytest.mark.parametrize('metric', ['answer_concentration', 'evidence_sufficiency'])
def test_missing_samples_do_not_inflate_metric(modules, metric):
    m = modules.metrics
    result = m.aggregate_samples(metric, [m.Sample('A', 10)] + [m.Sample(error='missing')] * 7)
    assert result['score'] == (.125 if metric == 'answer_concentration' else 1.25)
    assert result['valid_rate'] == .125


def test_self_report_averages_scores_independently_of_answer_identity(modules):
    m = modules.metrics
    result = m.aggregate_samples(m.METRICS[1], [m.Sample('C', 4), m.Sample('D', 10)])
    assert result['score'] == 7
    assert result['score_range'] == [0, 10]


@pytest.mark.parametrize('value', [True, -1, 11, '9', None, float('nan'), float('inf')])
def test_invalid_evidence_scores_are_rejected(modules, value):
    result = modules.metrics.parse_sample({'content': json.dumps({
        'answer': 'A', 'evidence_sufficiency': value})}, 'evidence_sufficiency')
    assert result.error and result.answer is None


def test_valid_json_fence_and_fractional_score(modules):
    parsed = modules.metrics.parse_sample({'content': '```json\n{"answer":"D","evidence_sufficiency":9.5}\n```'},
                                          'evidence_sufficiency')
    assert parsed.answer == 'D' and parsed.evidence_sufficiency == 9.5


def test_probe_tool_calls_and_reasoning_only_are_invalid(modules):
    m = modules.metrics
    assert m.parse_sample({'content': '{"answer":"D"}', 'tool_calls': [{}]}, m.METRICS[0]).error
    assert m.parse_sample({'content': None, 'reasoning_content': 'not a final answer'}, m.METRICS[0]).error


def test_abstention_concentration_is_reported_explicitly(modules):
    m = modules.metrics
    result = m.aggregate_samples(m.METRICS[0], [m.Sample('insufficient evidence')] * 4)
    assert result['score'] == 1 and result['abstention_count'] == 4


class FakeEnvironment:
    def __init__(self, *, sample_fn=None, value_fn=None, terminal_after=99, terminal_roots=(),
                 failed_roots=(), history=None, events=None, proposals=None, label='initial'):
        self.sample_fn, self.value_fn = sample_fn, value_fn
        self.terminal_after, self.terminal_roots = terminal_after, terminal_roots
        self.failed_roots, self.label = failed_roots, label
        self.history = copy.deepcopy(history or [{'role': 'user', 'content': 'history; IDs only'}])
        self.events = events if events is not None else []
        self.proposals = proposals if proposals is not None else []
        self.terminal, self.answer = False, None

    @property
    def branch(self):
        return next((m['branch'] for m in self.history if 'branch' in m), None)

    @property
    def steps(self):
        return sum('branch' in m for m in self.history)

    def fork(self, label):
        result = FakeEnvironment(sample_fn=self.sample_fn, value_fn=self.value_fn,
            terminal_after=self.terminal_after, terminal_roots=self.terminal_roots,
            failed_roots=self.failed_roots, history=self.history, events=self.events,
            proposals=self.proposals, label=label)
        result.terminal, result.answer = self.terminal, self.answer
        return result

    def propose(self, label):
        assert not self.terminal
        self.proposals.append(label)
        branch = self.branch
        if branch is None:
            branch = int(label.split('/root-')[1].split('/')[0]) if '/root-' in label else 0
        if branch in self.failed_roots:
            raise RuntimeError('simulated branch failure')
        return {'role': 'assistant', 'branch': branch,
                'terminal': self.steps + 1 >= self.terminal_after or branch in self.terminal_roots}

    def apply(self, message, label):
        assert not self.terminal
        self.history.append(copy.deepcopy(message))
        self.terminal = message['terminal']
        self.answer = f'diagnosis-{message["branch"]}' if self.terminal else None

    def probe(self, prompt, label):
        index = int(label.rsplit('-', 1)[-1])
        if self.sample_fn:
            return self.sample_fn(self, index)
        score = self.value_fn(self) if self.value_fn else (5 if self.branch is None else 7 + self.branch)
        return {'content': json.dumps({'answer': f'D{self.branch}', 'evidence_sufficiency': score})}

    def emit(self, kind, **fields):
        self.events.append({'kind': kind, **fields})


def config(modules, **overrides):
    return modules.core.SearchConfig(**{'metric': 'evidence_sufficiency', 'depth': 2,
        'candidates': 2, 'rollouts': 2, 'eval_samples': 2, 'max_steps': 2,
        'branch_workers': 1, 'eval_workers': 1, **overrides})


def test_depth_two_crosses_a_low_value_first_step(modules):
    def value(env):
        if env.branch is None:
            return 5
        return ([9, 1] if env.branch == 0 else [2, 8])[min(env.steps, 2) - 1]
    greedy = modules.core.search(FakeEnvironment(value_fn=value), config(modules, depth=1, max_steps=1))
    ahead = modules.core.search(FakeEnvironment(value_fn=value), config(modules))
    assert greedy['history'][-1]['branch'] == 0
    assert ahead['history'][-1]['branch'] == 1


def test_block_selection_allows_c_to_d_reversal(modules):
    def sample(env, index):
        if env.branch == 1:
            answer = 'D' if index < 98 else 'C'
        else:
            answer = 'C' if index < 95 else 'D'
        return {'content': json.dumps({'answer': answer})}
    env = FakeEnvironment(sample_fn=sample)
    result = modules.core.search(env, config(modules, metric='answer_concentration', eval_samples=100, rollouts=1))
    assert result['checkpoints'][0]['previous_score'] == .95
    assert result['checkpoints'][0]['selected_score'] == .98
    assert result['history'][-1]['branch'] == 1


@pytest.mark.parametrize('depth', [1, 2, 3])
def test_only_block_endpoints_are_assessed_and_whole_block_is_committed(modules, depth):
    env = FakeEnvironment()
    result = modules.core.search(env, config(modules, depth=depth, max_steps=depth * 2))
    positions = [e['committed_steps'] for e in env.events if e['kind'] == 'checkpoint_selected']
    assert positions == [depth, depth * 2]
    assert result['steps'] == depth * 2


def test_depth_one_assesses_each_candidate_once_not_repeated_max(modules):
    env = FakeEnvironment()
    result = modules.core.search(env, config(modules, depth=1, max_steps=1, rollouts=8))
    assessments = [e for e in env.events if e['kind'] == 'metric_evaluation']
    assert len(assessments) == 1 + 2  # initial state + two candidates
    assert len(result['checkpoints'][0]['candidate_endpoints']) == 2


def test_depth_zero_is_a_plain_agent_without_metric_probes(modules):
    env = FakeEnvironment(terminal_after=2, sample_fn=lambda *args: pytest.fail('No probe at depth zero'))
    result = modules.core.search(env, config(modules, depth=0, max_steps=3))
    assert result['prediction'] == 'diagnosis-0' and result['steps'] == 2
    assert result['checkpoints'] == []


def test_selected_terminal_is_returned_at_last_budget_step(modules):
    result = modules.core.search(FakeEnvironment(terminal_after=2), config(modules))
    assert result['stop'] == 'final_answer' and result['prediction'] == 'diagnosis-1'
    assert result['history'][-1]['terminal']


def test_terminal_does_not_continue_to_full_depth(modules):
    env = FakeEnvironment(terminal_roots=(1,), value_fn=lambda env: 10 if env.branch == 1 else 1)
    result = modules.core.search(env, config(modules, depth=3, max_steps=3))
    assert result['prediction'] == 'diagnosis-1' and result['steps'] == 1
    assert not any('/root-001/path-' in label for label in env.proposals)


def test_score_selection_is_not_overridden_by_answer_votes(modules):
    env = FakeEnvironment(terminal_roots=(0,), value_fn=lambda env: 1 if env.branch == 0 else 10)
    result = modules.core.search(env, config(modules, max_steps=2))
    assert result['checkpoints'][0]['selected'].split('/')[1] == 'root-001'
    assert result['prediction'] is None  # unfinished high-valued path, not a vote stop


def test_signed_gain_is_diagnostic_and_large_drops_are_not_preferred(modules):
    env = FakeEnvironment(value_fn=lambda env: 8 if env.branch is None else (9.5 if env.branch == 0 else 2))
    result = modules.core.search(env, config(modules, depth=1, max_steps=1))
    assert result['checkpoints'][0]['selected_score'] == 9.5
    assert result['checkpoints'][0]['signed_gain'] == 1.5


def test_remaining_budget_shortens_the_last_block(modules):
    result = modules.core.search(FakeEnvironment(), config(modules, depth=3, max_steps=4))
    assert result['steps'] == 4
    assert [c['horizon'] for c in result['checkpoints']] == [3, 1]


def test_one_failed_branch_does_not_erase_a_healthy_branch(modules):
    result = modules.core.search(FakeEnvironment(failed_roots=(0,), terminal_after=2), config(modules))
    assert result['prediction'] == 'diagnosis-1'


def test_no_valid_probes_fail_instead_of_artificial_high_confidence(modules):
    env = FakeEnvironment(sample_fn=lambda *args: {'content': None})
    result = modules.core.search(env, config(modules))
    assert result['stop'] == 'no_viable_branches' and result['prediction'] is None


def test_request_budget_is_a_distinct_stop(modules):
    def over_budget(*args):
        raise modules.core.RequestBudgetExceeded('limit')
    result = modules.core.search(FakeEnvironment(sample_fn=over_budget), config(modules))
    assert result['stop'] == 'request_budget' and result['error'] == 'limit'


@pytest.mark.parametrize('field,value', [('depth', -1), ('max_steps', 0), ('candidates', 0),
    ('rollouts', 0), ('eval_samples', 0), ('eval_workers', 0), ('branch_workers', 0)])
def test_invalid_settings_fail_before_execution(modules, field, value):
    with pytest.raises(ValueError):
        config(modules, **{field: value})


def test_concentration_requires_two_samples(modules):
    with pytest.raises(ValueError):
        config(modules, metric='answer_concentration', eval_samples=1)


def test_baseline_jobs_are_shared_between_metrics(modules):
    jobs = modules.run.plan_jobs(['case'], list(modules.metrics.METRICS), [0, 1, 2, 3], 1)
    assert len(jobs) == 1 + 3 * len(modules.metrics.METRICS)
    assert sum(j['depth'] == 0 for j in jobs) == 1


def test_main_input_does_not_include_gold_options_or_direct_images(modules):
    history = modules.run.build_history({'clinical_history': 'History text', 'correct_answer_text': 'SECRET_GOLD',
        'imaging_findings': 'SECRET_FINDINGS', 'options': 'SECRET_OPTIONS'}, {'image-1': '/private/image.png'})
    encoded = json.dumps(history)
    assert 'image-1' in encoded
    assert all(secret not in encoded for secret in ('SECRET_GOLD', 'SECRET_FINDINGS', 'SECRET_OPTIONS', '/private/image.png'))
    assert all(isinstance(m['content'], str) for m in history)


def test_terminal_probe_uses_evidence_context_not_the_proposed_answer(modules, monkeypatch):
    monkeypatch.setattr(importlib.import_module('ama.tools'), 'load_tools', lambda *a, **k: [])
    seen = []
    provider = SimpleNamespace(complete=lambda history, *a, **kw: seen.append((history, kw)) or
        {'message': {'content': '{"answer":"D"}'}})
    env = modules.run.Environment(provider, {}, [], [{'role': 'user', 'content': 'history'}])
    env.apply({'role': 'assistant', 'content': 'Final diagnosis: PROPOSED_SECRET'}, 'test')
    env.probe('give JSON', 'probe')
    assert 'PROPOSED_SECRET' not in json.dumps(seen)
    assert seen[0][1]['tools'] is None
    assert env.history[-1]['content'].endswith('PROPOSED_SECRET')


def test_explicit_final_field_parser_rejects_prose_and_conflicts(modules):
    parse = modules.core.final_diagnosis
    assert parse('## Final diagnosis:\nCrohn disease') == 'Crohn disease'
    assert parse('Likely Crohn disease') is None
    assert parse('Final diagnosis: A\nFinal diagnosis: B') is None


def test_provider_records_requests_reasoning_and_usage_without_network(modules, tmp_path, monkeypatch):
    class Model:
        def __init__(self, name, config, timeout):
            self.on_request, self.config = None, config
            self.last_usage, self.last_finish_reason = {'total_tokens': 3}, 'stop'
        def complete(self, history, tools=None):
            self.on_request({'endpoint': self.config['base_url'] + '/chat/completions',
                             'payload': {'messages': history, 'tools': tools}})
            return {'content': '{"answer":"D"}', 'reasoning_content': 'Synthetic test reasoning'}
    monkeypatch.setattr(modules.run, 'Model', Model)
    trace = modules.run.Trace(tmp_path)
    provider = modules.run.Provider('test', {}, ['http://fake/v1'], trace)
    reply = provider.complete([{'role': 'user', 'content': 'probe'}], label='probe')
    assert reply['message']['reasoning_content']
    assert provider.usage['total_tokens'] == 3
    assert list(tmp_path.glob('provider/*/request.json.gz'))
    events = [json.loads(s) for s in (tmp_path / 'trace.jsonl').read_text().splitlines()]
    assert events[-1]['reasoning_status'] == 'provided'


def test_transport_retry_does_not_retry_a_generated_invalid_answer(modules, tmp_path, monkeypatch):
    calls = []
    class Model:
        def __init__(self, *args):
            self.last_usage, self.last_finish_reason = {}, 'stop'
        def complete(self, history, tools=None):
            calls.append(1)
            if len(calls) == 1:
                raise modules.run.ModelError('model connection failed: TimeoutError')
            return {'content': 'invalid probe format'}
    monkeypatch.setattr(modules.run, 'Model', Model)
    monkeypatch.setattr(modules.run.time, 'sleep', lambda seconds: None)
    provider = modules.run.Provider('test', {}, ['http://fake/v1'], modules.run.Trace(tmp_path))
    reply = provider.complete([], label='probe')
    sample = modules.metrics.parse_sample(reply['message'], 'answer_concentration')
    assert sample.error and len(calls) == 2


def test_completed_job_is_reused_and_checksum_protected(modules, tmp_path):
    job = {'metric': 'baseline', 'depth': 0, 'case_id': 'case', 'repeat': 1}
    folder = tmp_path / 'jobs/baseline/depth-0/case/repeat-01'
    modules.run.save(folder / 'result.json', {'prediction': 'saved'})
    (folder / 'result.sha256').write_text(modules.run.digest(folder / 'result.json'))
    assert modules.run.run_job(tmp_path, job, {}, {})['prediction'] == 'saved'
    (folder / 'result.json').write_text('{}')
    with pytest.raises(ValueError, match='checksum'):
        modules.run.run_job(tmp_path, job, {}, {})


def test_completed_attempt_is_recovered_without_resampling(modules, tmp_path):
    job = {'metric': 'baseline', 'depth': 0, 'case_id': 'case', 'repeat': 1}
    folder = modules.run.job_folder(tmp_path, job)
    path = folder / 'attempt-01/result.json'
    modules.run.save(path, {**job, 'prediction': 'preserved'})
    path.with_name('result.sha256').write_text(modules.run.digest(path))
    recovered = modules.run.saved_job(tmp_path, job)
    assert recovered['prediction'] == 'preserved'
    assert (folder / 'result.json').exists()


@pytest.mark.parametrize('depth', [0, 1, 2, 3])
def test_real_runtime_loop_saves_full_trace_and_keeps_gold_out_of_requests(modules, tmp_path, monkeypatch, depth):
    from ama.tools import ToolResult
    from ama.image_analysis_tools import ImageAnalyzer, SII_IMAGE_TOOL
    calls = []
    class Model:
        def __init__(self, name, cfg, timeout):
            self.config, self.on_request = cfg, None
            self.last_usage, self.last_finish_reason = {'total_tokens': 3}, 'stop'
        def complete(self, history, tools=None):
            calls.append((history, tools))
            self.on_request({'endpoint': self.config['base_url'] + '/chat/completions',
                             'payload': {'messages': history, 'tools': tools}})
            if history[-1]['content'].startswith('Based only on the case'):
                text = json.dumps({'answer': 'D', 'evidence_sufficiency': 8})
            elif not any(m['role'] == 'tool' for m in history):
                return {'role': 'assistant', 'content': None, 'reasoning_content': 'Synthetic test reasoning',
                        'tool_calls': [{'id': 'lookup', 'type': 'function', 'function': {
                            'name': SII_IMAGE_TOOL, 'arguments': '{"query":"test query","image_ids":["image-1"]}'}}]}
            else:
                text = 'Final diagnosis: D'
            return {'role': 'assistant', 'content': text, 'reasoning_content': 'Synthetic test reasoning'}
    def caption(self, query, image_ids):
        return ToolResult(text='Synthetic evidence', evidence_ids=image_ids, metadata={'test': True})

    monkeypatch.setattr(modules.run, 'Model', Model)
    monkeypatch.setattr(ImageAnalyzer, 'analyze', caption)
    config_value = modules.core.SearchConfig(metric='evidence_sufficiency', depth=1,
        candidates=2, rollouts=1, eval_samples=2, max_steps=3, branch_workers=1, eval_workers=1)
    from dataclasses import asdict
    plan = {'model': 'fake', 'generation_config': {}, 'base_urls': ['http://fake/v1'],
            'max_inflight': 2, 'max_api_calls': 200, 'timeout': 2, 'input_experiment': str(tmp_path),
            'metrics': ['evidence_sufficiency'], 'settings': {'evidence_sufficiency': asdict(config_value)},
            'tools': [SII_IMAGE_TOOL]}
    row = {'case': {'clinical_history': 'Clinical information', 'images': []},
           'images': {}, 'reference': {'correct_answer_text': 'SECRET_GOLD'}}
    job = {'case_id': 'case', 'repeat': 1, 'metric': 'baseline' if depth == 0 else 'evidence_sufficiency',
           'depth': depth}
    result = modules.run.run_job(tmp_path, job, plan, row)
    assert result['stop'] == 'final_answer' and result['prediction'] == 'D'
    assert result['steps'] == 2
    assert 'SECRET_GOLD' not in json.dumps(calls)
    attempt = tmp_path / result['attempt_path']
    events = [json.loads(x) for x in (attempt / 'trace.jsonl').read_text().splitlines()]
    assert any(e['kind'] == 'tool_result' and e['metadata'].get('test') for e in events)
    assert any(e['kind'] == 'model_response' and e['message'].get('reasoning_content') for e in events)
    assert any(e['kind'] == 'metric_evaluation' for e in events) == (depth > 0)
    request_count = len(calls)
    assert modules.run.run_job(tmp_path, job, plan, row)['prediction'] == 'D'
    assert len(calls) == request_count
    assert (attempt / 'checksums.json').exists()


def test_plan_is_safe_by_default_and_rejects_resume_without_output(modules):
    args = modules.run.parser().parse_args([])
    assert not args.execute and args.rollouts == 1
    with pytest.raises(ValueError, match='--resume requires --output'):
        modules.run.load_plan(modules.run.parser().parse_args(['--resume']))


def test_summary_reuses_one_baseline_without_doubling_samples(modules):
    plan = {'metrics': list(modules.metrics.METRICS), 'depths': [0], 'case_ids': ['case'],
            'repeats': 1, 'expected_jobs': 1}
    summary = modules.run.summarize(plan, [{'metric': 'baseline', 'depth': 0, 'f1': .5, 'stop': 'final_answer'}])
    assert summary['completed'] == 1
    assert [g['mean_f1'] for g in summary['groups']] == [.5] * len(modules.metrics.METRICS)


def test_oracle_uses_fixed_denominator_and_worst_score_for_missing(modules):
    m = modules.metrics
    result = m.aggregate_samples('oracle_similarity', [
        m.Sample(answer='D', oracle_similarity=1), m.Sample(error='missing')])
    assert result['score'] == 0 and result['valid_samples'] == 1


def test_oracle_terminal_scores_the_actual_answer_without_resampling(modules):
    from dataclasses import replace
    env = FakeEnvironment(terminal_roots=(0, 1))
    def scorer(samples, label):
        return [replace(s, oracle_similarity=1 if s.answer == 'diagnosis-1' else 0) for s in samples]
    original_fork = FakeEnvironment.fork
    def fork(self, label):
        new = original_fork(self, label)
        new.score_oracle = scorer
        return new
    env.score_oracle = scorer
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FakeEnvironment, 'fork', fork)
        env.probe = lambda *args: {'content': '{"answer":"initial"}'}
        result = modules.core.search(env, config(modules, metric='oracle_similarity', depth=1, max_steps=1))
    assert result['prediction'] == 'diagnosis-1'
    terminal_values = result['checkpoints'][0]['candidate_endpoints']
    assert all(row['evaluation']['requested_samples'] == 1 for row in terminal_values)


def test_gold_only_reaches_oracle_embedding_evaluator(modules):
    oracle = importlib.import_module('oracle_metric_v2')
    observed = []
    class Embeddings:
        def vectors(self, texts, trace, label):
            observed.append(texts)
            return [[1., 0.], [1., 0.], [0., 1.]]
    scorer = oracle.OracleScorer('GOLD_ONLY', Embeddings(), None)
    samples = scorer.score([modules.metrics.Sample('matching'), modules.metrics.Sample('other')], 'test')
    assert observed == [['GOLD_ONLY', 'matching', 'other']]
    assert [s.oracle_similarity for s in samples] == [1., 0.]
    assert 'GOLD_ONLY' not in modules.metrics.PROBE_PROMPTS['oracle_similarity']


def test_case_providers_share_global_four_replica_capacity(modules):
    from concurrent.futures import ThreadPoolExecutor
    import threading,time
    pool = modules.run.ReplicaSlots(['a','b','c','d'], 4)
    maximum, running = [0], [0]
    lock = threading.Lock()
    def task(index):
        with pool.reserve():
            with lock:
                running[0] += 1
                maximum[0] = max(maximum[0], running[0])
            time.sleep(.005)
            with lock: running[0] -= 1
    with ThreadPoolExecutor(max_workers=12) as executor:
        list(executor.map(task, range(24)))
    assert maximum[0] <= 4
    assert sum(pool.total) == 24 and all(n > 0 for n in pool.total)
    assert pool.active == [0,0,0,0]


def test_multiple_providers_sharing_a_trace_get_unique_request_artifacts(modules, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    class Model:
        def __init__(self, *args):
            self.last_usage, self.last_finish_reason = {}, 'stop'
        def complete(self, history, tools=None):
            self.on_request({'endpoint':'http://fake/v1/chat/completions','payload':{'messages':history}})
            return {'content':'OK'}
    monkeypatch.setattr(modules.run,'Model',Model)
    trace=modules.run.Trace(tmp_path)
    providers=[modules.run.Provider('test',{},['http://fake/v1'],trace) for _ in range(4)]
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(lambda provider:provider.complete([],label='test'),providers))
    assert len(list(tmp_path.glob('provider/*/response.json'))) == 4


def test_posthoc_f1_retains_the_existing_lowercase_multiset_protocol(modules):
    assert modules.run.token_f1('A A B', 'a b b') == pytest.approx(2 / 3)
    assert modules.run.token_f1('Straße', 'STRASSE') == 0  # F1 uses lower(), not category casefold().
    assert modules.run.token_f1('Ａ', 'a') == 1


@pytest.mark.parametrize('value', ['direct', 'http://127.0.0.1:13678'])
def test_explicit_proxy_policy_overrides_inherited_proxy_and_bypasses_models(modules, monkeypatch, value):
    import os
    for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy'):
        monkeypatch.setenv(key, 'http://old.invalid:1')
    monkeypatch.setenv('NO_PROXY', 'existing.example')
    monkeypatch.setenv('no_proxy', 'lowercase.example')
    modules.run.configure_proxy(value)
    assert os.environ.get('http_proxy') == (None if value == 'direct' else value)
    assert 'ALL_PROXY' not in os.environ
    assert all(host in os.environ['no_proxy'] for host in ('127.0.0.1', 'localhost', 'existing.example', 'lowercase.example'))
