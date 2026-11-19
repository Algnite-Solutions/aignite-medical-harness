"""Offline counterexamples against the unchanged copied search algorithms.

The tests intentionally assert observed legacy behavior, including defects. Passing
means the counterexample was reproduced, not that the search contract is correct.
No models, embeddings, datasets or network services are used.
"""
from __future__ import annotations

import importlib
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
import urllib.request

import pytest


SOURCE = Path(__file__).resolve().parents[1]


class SerialExecutor:
    """Fix execution order to make simulated stochastic evaluations reproducible."""
    def __init__(self, max_workers=None):
        if max_workers is not None and max_workers <= 0:
            raise ValueError('max_workers must be greater than 0')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def map(self, fn, values):
        return map(fn, values)


def action(branch, count=1):
    return {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': f'{branch}-{i}', 'type': 'function', 'function': {
            'name': 'read_evidence', 'arguments': json.dumps({'query': branch})}}
        for i in range(count)]}


def answer(diagnosis):
    return {'role': 'assistant', 'content': f'Final diagnosis: {diagnosis}'}


def branch_of(state):
    return next((json.loads(m['tool_calls'][0]['function']['arguments'])['query']
                 for m in state if m.get('tool_calls')), None)


def action_steps(state):
    return sum(bool(m.get('tool_calls')) for m in state)


@pytest.fixture
def legacy(monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError('Network is prohibited in the search logic audit')

    monkeypatch.setattr(socket.socket, 'connect', no_network)
    monkeypatch.setattr(socket, 'create_connection', no_network)
    monkeypatch.setattr(urllib.request, 'urlopen', no_network)
    names = ('config', 'endpoints', 'plain_diagnosis', 'consistency_select',
             'oracle_select', 'lookahead_select')
    missing = object()
    previous = {name: sys.modules.pop(name, missing) for name in names}
    monkeypatch.syspath_prepend(str(SOURCE))
    try:
        module = importlib.import_module('lookahead_select')
        monkeypatch.setattr(module, 'ThreadPoolExecutor', SerialExecutor)
        yield module
    finally:
        for name in names:
            sys.modules.pop(name, None)
            if previous[name] is not missing:
                sys.modules[name] = previous[name]


def simulate(legacy, monkeypatch, *, depth=2, signal='sim', n=2,
             min_votes=99, max_steps=None, baseline=.5, outer=None,
             rollout=None, endpoint=None, has_reference=True):
    """Exercise the original run_case; replace only environment and sampled values."""
    evaluations = []
    instances = []
    outer = outer or (lambda state, count: [action('A' if i == 0 else 'B')
                                          for i in range(count)])
    rollout = rollout or (lambda state: action('continue'))
    endpoint = endpoint or (lambda state: .5)

    class Environment:
        def __init__(self, *args):
            self.state = [{'role': 'system', 'content': 'test system'},
                          {'role': 'user', 'content': 'clinical history; image IDs only'}]
            instances.append(self)

        def ask_n(self, state=None, n=2):
            if state is None:
                return outer(self.state, n)
            value = evaluate(state)
            return [{'_value': value, 'role': 'assistant', 'content': 'evaluation'}
                    for _ in range(n)]

        def ask(self, state):
            return rollout(state)

        def execute(self, state, message):
            return state + [message] + [
                {'role': 'tool', 'tool_call_id': call['id'], 'content': 'observation'}
                for call in message.get('tool_calls', [])]

    def evaluate(state):
        evaluations.append(state)
        return endpoint(state)

    monkeypatch.setattr(legacy, 'LookSearch', Environment)
    monkeypatch.setattr(legacy, 'confidence',
                        lambda messages: messages[0].get('_value', baseline))
    monkeypatch.setattr(legacy.O, 'direct_answers',
                        lambda temperature, state, m: [evaluate(state)] * m)
    monkeypatch.setattr(legacy.O, 'pool_report',
                        lambda values, reference: {'mean_sim': sum(values) / len(values)})
    monkeypatch.setattr(legacy.O, 'score_answers',
                        lambda answers, reference: [1. if a == 'Correct' else 0.
                                                   for a in answers])
    targets = {'case': SimpleNamespace(turns={'t1': {'correct_answer_text': 'Correct'}})}
    dataset = SimpleNamespace(targets=targets if has_reference else {})
    result = legacy.run_case('case', dataset, Path('/no-dataset'), '', None,
                             signal, depth, n, 2, min_votes,
                             depth if max_steps is None else max_steps)
    return result, instances[0], evaluations


def test_depth_two_can_cross_an_immediate_reward_valley(legacy, monkeypatch):
    def value(state):
        if action_steps(state) == 1:
            return .9 if branch_of(state) == 'A' else .2
        return .1 if branch_of(state) == 'A' else .8

    greedy, _, _ = simulate(legacy, monkeypatch, depth=1, endpoint=value)
    ahead, environment, _ = simulate(legacy, monkeypatch, depth=2, endpoint=value)
    assert greedy['log'][0]['chosen'] == 0
    assert ahead['log'][0]['chosen'] == 1
    assert branch_of(environment.state) == 'B'
    assert action_steps(environment.state) == 2


@pytest.mark.parametrize('depth', [1, 2, 3, 4])
def test_nonterminal_blocks_are_evaluated_and_committed_at_depth(legacy, monkeypatch, depth):
    result, environment, evaluations = simulate(
        legacy, monkeypatch, depth=depth, max_steps=depth * 2)
    assert result['rounds'] == 2
    assert action_steps(environment.state) == depth * 2
    assert {action_steps(state) for state in evaluations} == {depth, depth * 2}


def test_depth_one_repeats_same_state_and_maximizes_evaluation_noise(legacy, monkeypatch):
    values = {'A': iter([.2, .9]), 'B': iter([.6, .6])}
    result, _, evaluations = simulate(
        legacy, monkeypatch, depth=1,
        endpoint=lambda state: next(values[branch_of(state)]))
    assert result['log'][0]['chosen'] == 0  # max(.2,.9) beats max(.6,.6)
    assert len(evaluations) == 4
    assert (.2 + .9) / 2 < (.6 + .6) / 2


def test_absolute_consistency_change_prefers_a_large_collapse(legacy, monkeypatch):
    result, _, _ = simulate(
        legacy, monkeypatch, depth=1, signal='delta', baseline=.8,
        endpoint=lambda state: .95 if branch_of(state) == 'A' else .2)
    assert result['log'][0]['chosen'] == 1
    assert result['log'][0]['rollouts'][1]['metric'] == .6


def test_majority_can_override_the_oracle_best_branch_before_commit(legacy, monkeypatch):
    result, environment, _ = simulate(
        legacy, monkeypatch, n=5, min_votes=4,
        outer=lambda state, n: [answer('Wrong') for _ in range(4)] + [action('A')],
        endpoint=lambda state: 1.)
    assert max(x['metric'] for x in result['log'][0]['rollouts']) == 1.
    assert result['prediction'] == 'Wrong'
    assert result['log'][0]['chosen'] is None
    assert environment.state == [{'role': 'system', 'content': 'test system'},
                                 {'role': 'user', 'content': 'clinical history; image IDs only'}]
    assert result['trajectory'][-1]['role'] == 'user'


def test_four_of_eight_roots_can_stop_because_abstentions_are_excluded(legacy, monkeypatch):
    result, _, _ = simulate(
        legacy, monkeypatch, n=8, min_votes=4,
        outer=lambda state, n: [answer('Wrong') for _ in range(4)] +
                               [action('A') for _ in range(4)])
    assert result['prediction'] == 'Wrong'
    assert result['stop'] == 'majority_answer'


def test_one_shared_bad_prefix_gets_more_votes_than_one_direct_answer(legacy, monkeypatch):
    result, _, _ = simulate(
        legacy, monkeypatch, n=4, min_votes=4,
        outer=lambda state, n: [answer('Correct'), action('bad'),
                               action('silent'), action('silent')],
        rollout=lambda state: answer('Wrong') if branch_of(state) == 'bad'
                              else action('continue'))
    assert result['prediction'] == 'Wrong'  # four siblings beat one direct answer


def test_selected_terminal_answer_is_lost_at_budget_exhaustion(legacy, monkeypatch):
    result, environment, _ = simulate(
        legacy, monkeypatch, depth=1, min_votes=4,
        outer=lambda state, n: [answer('Correct'), action('A')],
        endpoint=lambda state: .1)
    assert result['log'][0]['chosen'] == 0
    assert environment.state[-1] == answer('Correct')
    assert result['stop'] == 'max_steps'
    assert result['prediction'] is None


def test_terminal_rollout_is_resampled_instead_of_scoring_its_actual_answer(legacy, monkeypatch):
    result, environment, evaluations = simulate(
        legacy, monkeypatch,
        rollout=lambda state: answer('Correct' if branch_of(state) == 'A' else 'Wrong'),
        endpoint=lambda state: .1 if branch_of(state) == 'A' else .9)
    assert all(state[-1]['content'].startswith('Final diagnosis:') for state in evaluations)
    assert result['log'][0]['chosen'] == 1
    assert environment.state[-1] == answer('Wrong')


@pytest.mark.parametrize('depth', [0, -1])
def test_invalid_nonpositive_depth_is_silently_accepted(legacy, monkeypatch, depth):
    result, environment, _ = simulate(legacy, monkeypatch, depth=depth, max_steps=1)
    assert result['depth'] == depth
    assert action_steps(environment.state) == 1


def test_depth_larger_than_step_budget_overruns_budget(legacy, monkeypatch):
    _, environment, _ = simulate(legacy, monkeypatch, depth=3, max_steps=1)
    assert action_steps(environment.state) == 3


def test_zero_step_budget_still_executes_a_block(legacy, monkeypatch):
    _, environment, _ = simulate(legacy, monkeypatch, depth=2, max_steps=0)
    assert action_steps(environment.state) == 2


def test_sim_signal_does_not_reject_missing_gold(legacy, monkeypatch):
    result, _, _ = simulate(legacy, monkeypatch, has_reference=False)
    assert result['reference'] is None
    assert result['log'][0]['rollouts']


def test_branch_failure_aborts_whole_case(legacy, monkeypatch):
    def rollout(state):
        if branch_of(state) == 'B':
            raise RuntimeError('one failed exploration branch')
        return action('continue')

    with pytest.raises(RuntimeError, match='one failed exploration branch'):
        simulate(legacy, monkeypatch, rollout=rollout)


def test_consistency_is_one_for_identical_wrong_answers(legacy, monkeypatch):
    monkeypatch.setattr(legacy.CS, 'embed', lambda texts: [[1., 0.] for _ in texts])
    assert legacy.CS.confidence([answer('Wrong') for _ in range(8)]) == 1.


def test_consistency_with_one_sample_is_zero_not_an_estimate(legacy, monkeypatch):
    monkeypatch.setattr(legacy.CS, 'embed', lambda texts: [[1., 0.] for _ in texts])
    assert legacy.CS.confidence([answer('Correct')]) == 0.


def test_oracle_mean_ignores_failed_answer_samples(legacy, monkeypatch):
    monkeypatch.setattr(legacy.O, 'score_answers',
                        lambda answers, ref: [1. if a else -1. for a in answers])
    report = legacy.O.pool_report(['Correct'] + [None] * 7, 'Correct')
    assert report['mean_sim'] == 1.
    assert report['frac_ge_08'] == .125


def test_parser_can_treat_a_non_answer_as_a_diagnosis(legacy):
    from plain_diagnosis import extract_diagnosis
    assert extract_diagnosis('I need more information') == 'I need more information'


def test_trajectory_export_drops_separate_reasoning(legacy):
    from plain_diagnosis import build_trajectory
    trace = build_trajectory([{'role': 'assistant', 'content': 'Final diagnosis: Correct',
                              'reasoning_content': 'API-provided reasoning'}])
    assert trace == [{'role': 'assistant', 'text': 'Final diagnosis: Correct'}]


def test_one_model_step_can_execute_multiple_tools(legacy):
    observed = []
    search = object.__new__(legacy.CS.Search)
    search.tools = {'read_evidence': SimpleNamespace(invoke=lambda arguments: (
        observed.append(arguments) or SimpleNamespace(text='observation', evidence_ids=[])))}
    state = search.execute([], action('A', count=3))
    assert action_steps(state) == 1
    assert len(observed) == 3
    assert sum(m['role'] == 'tool' for m in state) == 3


def test_network_guard_is_active(legacy):
    with pytest.raises(AssertionError, match='Network is prohibited'):
        socket.create_connection(('127.0.0.1', 8000))
