"""Block-end selection with shared semantics for depth 1/2/3; depth 0 is plain Agent.

No legacy imports, absolute deltas or vote stop. Oracle labels stay in its evaluator.
The environment protocol makes the algorithm testable without model services.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, dataclass
import math
import re

from metrics_v2 import METRICS, PROBE_PROMPTS, Sample, aggregate_samples, normalize_answer, parse_sample, extract_final_answer


class RequestBudgetExceeded(RuntimeError):
    pass


def final_diagnosis(text):
    """Only accept an explicit final field; never infer from prose or reasoning."""
    return extract_final_answer(text)


@dataclass(frozen=True)
class SearchConfig:
    metric: str = 'answer_concentration'
    depth: int = 1
    candidates: int = 8
    rollouts: int = 1
    eval_samples: int = 8
    max_steps: int = 32
    branch_workers: int = 4
    eval_workers: int = 8
    semantic_similarity_floor: float = .8

    def __post_init__(self):
        if self.metric not in METRICS:
            raise ValueError('Unknown metric')
        for name in ('depth', 'candidates', 'rollouts', 'eval_samples', 'max_steps',
                     'branch_workers', 'eval_workers'):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == 'depth' else 1):
                raise ValueError(f'{name} must be an integer >= {0 if name == "depth" else 1}')
        if (isinstance(self.semantic_similarity_floor, bool) or not isinstance(self.semantic_similarity_floor, (int, float))
                or not math.isfinite(self.semantic_similarity_floor) or not 0 <= self.semantic_similarity_floor < 1):
            raise ValueError('Semantic similarity floor must be in [0, 1)')
        if self.depth > 0 and self.metric in ('answer_concentration', 'semantic_concentration') and self.eval_samples < 2:
            raise ValueError('Answer concentration requires at least two samples')


def assess(environment, config, label):
    """Fresh direct answers; these probes never enter the committed Agent history."""
    def one(index):
        try:
            message = environment.probe(PROBE_PROMPTS[config.metric], f'{label}/sample-{index:03d}')
            sample = parse_sample(message, config.metric)
        except RequestBudgetExceeded:
            raise
        except Exception as exc:
            sample = Sample(error=f'{type(exc).__name__}: {exc}')
        environment.emit('metric_sample', label=label, index=index,
                         expected_samples=config.eval_samples, sample=asdict(sample),
                         normalized_answer=normalize_answer(sample.answer) if sample.answer else None)
        return sample

    if config.metric == 'oracle_similarity' and environment.terminal:
        # The selected END really commits this answer, so score that actual answer.
        samples = [Sample(answer=environment.answer)]
    else:
        with ThreadPoolExecutor(max_workers=config.eval_workers) as executor:
            samples = list(executor.map(one, range(config.eval_samples)))
    if config.metric == 'oracle_similarity':
        try:
            samples = environment.score_oracle(samples, label)
        except RequestBudgetExceeded:
            raise
        except Exception as exc:
            samples = [Sample(error=f'Oracle evaluator failed: {type(exc).__name__}: {exc}') for _ in samples]
    if config.metric == 'semantic_concentration':
        try:
            result = environment.score_semantic(samples, label, config.semantic_similarity_floor)
        except RequestBudgetExceeded:
            raise
        except Exception as exc:
            failed = [Sample(error=f'Semantic evaluator failed: {type(exc).__name__}: {exc}') for _ in samples]
            result = aggregate_samples(config.metric, failed, answer_vectors={},
                                       similarity_floor=config.semantic_similarity_floor,
                                       anchor_answer=environment.answer if environment.terminal else None)
    else:
        result = aggregate_samples(config.metric, samples)
    environment.emit('metric_evaluation', label=label, **result)
    return result


def search(environment, config: SearchConfig, *, assess_fn=None):
    """Environment: fork, propose, apply, probe, emit, history, terminal, answer.

An assistant response is one action; it can contain multiple tool calls. A valid
selected terminal is absorbing and returned immediately. Failed branches are
recorded and excluded, never assigned an artificial high metric.
"""
    evaluate = assess if assess_fn is None else assess_fn
    committed = environment
    steps, checkpoint = 0, 0
    checkpoints = []

    def finish(stop, error=None):
        result = {'stop': stop, 'prediction': committed.answer if committed.terminal else None,
                  'steps': steps, 'depth': config.depth, 'metric': config.metric,
                  'history': copy.deepcopy(committed.history), 'checkpoints': checkpoints,
                  'error': error}
        committed.emit('search_finished', **result)
        return result

    try:
        committed.emit('search_started', config=asdict(config))
        if config.depth == 0:
            while steps < config.max_steps:
                message = committed.propose(f'plain/step-{steps + 1:03d}')
                committed.apply(message, f'plain/step-{steps + 1:03d}')
                steps += 1
                committed.emit('branch_step', label=f'plain/step-{steps:03d}',
                               step=steps, terminal=committed.terminal,
                               prediction=committed.answer)
                if committed.terminal:
                    return finish('final_answer')
            return finish('max_steps')

        previous = evaluate(committed, config, 'initial')
        while steps < config.max_steps:
            checkpoint += 1
            horizon = min(config.depth, config.max_steps - steps)
            prefix = f'checkpoint-{checkpoint:03d}'
            committed.emit('checkpoint_started', checkpoint=checkpoint, label=prefix,
                           horizon=horizon, committed_steps=steps,
                           previous_evaluation=previous)

            def root(index):
                label = f'{prefix}/root-{index:03d}'
                committed.emit('branch_started', label=label, root=index)
                branch = committed.fork(label)
                try:
                    branch.apply(branch.propose(label + '/step-001'), label + '/step-001')
                    branch.emit('branch_step', label=label + '/step-001', step=1,
                                terminal=branch.terminal, prediction=branch.answer)
                    return index, branch
                except RequestBudgetExceeded:
                    raise
                except Exception as exc:
                    committed.emit('branch_error', label=label, error=f'{type(exc).__name__}: {exc}')
                    return index, None

            with ThreadPoolExecutor(max_workers=config.branch_workers) as executor:
                roots = list(executor.map(root, range(config.candidates)))
            tasks = [(index, rollout, branch) for index, branch in roots if branch is not None
                     for rollout in range(1 if horizon == 1 or branch.terminal else config.rollouts)]

            def extend(task):
                index, rollout, first = task
                label = f'{prefix}/root-{index:03d}/path-{rollout:03d}'
                branch = first.fork(label)
                used = 1
                try:
                    while used < horizon and not branch.terminal:
                        branch.apply(branch.propose(f'{label}/step-{used + 1:03d}'),
                                     f'{label}/step-{used + 1:03d}')
                        used += 1
                        branch.emit('branch_step', label=f'{label}/step-{used:03d}',
                                    step=used, terminal=branch.terminal, prediction=branch.answer)
                    evaluation = evaluate(branch, config, label + '/evaluate')
                    return {'label': label, 'root': index, 'path': rollout, 'steps': used,
                            'evaluation': evaluation, 'environment': branch}
                except RequestBudgetExceeded:
                    raise
                except Exception as exc:
                    committed.emit('branch_error', label=label, error=f'{type(exc).__name__}: {exc}')
                    return None

            with ThreadPoolExecutor(max_workers=config.branch_workers) as executor:
                outcomes = list(executor.map(extend, tasks))
            viable = [r for r in outcomes if r and r['evaluation']['usable']]
            if not viable:
                return finish('no_viable_branches')
            # executor.map preserves root/path order; ties use the earliest label.
            best = max(viable, key=lambda row: row['evaluation']['score'])
            before = previous['score'] if previous.get('usable') else None
            summary = {'checkpoint': checkpoint, 'horizon': horizon, 'selected': best['label'],
                       'previous_score': before, 'selected_score': best['evaluation']['score'],
                       'signed_gain': best['evaluation']['score'] - before if before is not None else None,
                       'candidate_endpoints': [{k: v for k, v in row.items() if k != 'environment'}
                                               for row in outcomes if row],
                       'committed_actions': best['steps']}
            checkpoints.append(summary)
            committed = best['environment']
            steps += best['steps']
            previous = best['evaluation']
            committed.emit('checkpoint_selected', **summary, committed_steps=steps,
                           history=copy.deepcopy(committed.history))
            if committed.terminal:
                return finish('final_answer')
        return finish('max_steps')
    except RequestBudgetExceeded as exc:
        return finish('request_budget', str(exc))
    except Exception as exc:
        return finish('error', f'{type(exc).__name__}: {exc}')
