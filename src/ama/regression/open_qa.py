"""Bind OpenQA judge replies to the exact requests used in offline regression scoring.

The trusted operator alone calls the internal judge after inference. The candidate
scorer receives a read-only response sequence, with no network or credentials.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

from ..data import load_eval_config
from ..evaluation.answer import AnswerEvaluation
from ..evaluation.dispatch import evaluate_run
from ..evaluation.schemas import EvaluationConfig
from ..model import Model
from ..recorder import write_json
from ..trajectory import TrajectoryReader
from .config import RegressionError
from .inputs import canonical, no_symlinks, read_json

JUDGE = 'dgx-qwen36'


def judge_config(models):
    """Use the reviewed internal rubric service, independent of the agent."""
    config = models.get(JUDGE, {})
    if (config.get('base_url', '').rstrip('/') != 'http://10.214.105.106:8000/v1'
            or config.get('model') != 'qwen3.6'):
        raise RegressionError('judge_configuration_invalid')
    return {**config, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False}}


def validate_rules(config):
    """Pin the regression judge at preparation, recording and replay."""
    if (not isinstance(config, EvaluationConfig) or not config.answer.enabled
            or config.answer.judge_model != JUDGE):
        raise RegressionError('scorer_mismatch')
    return config


def load_rules(path):
    return validate_rules(load_eval_config(path))


class _Recorder:
    def __init__(self, model, deadline):
        self.model, self.deadline = model, deadline
        self.replies = []

    def complete(self, messages):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise RegressionError('run_budget_exhausted')
        self.model.timeout = min(self.model.timeout, remaining)
        response = self.model.complete(messages)
        self.replies.append([canonical(messages), response['content']])
        return response


def record_replies(run, lock, inputs, resources, config, destination, *, timeout, deadline):
    for name in ('manifest.json', 'messages.json', 'decisions.jsonl', 'diagnostics.jsonl'):
        no_symlinks(run / name)
    reader = TrajectoryReader(run)
    if (reader.manifest['episode_ids'] != lock.episode_ids
            or reader.manifest['expected_turns'] != lock.expected_turns):
        raise RegressionError('cohort_or_turn_drift')
    rules = load_rules(resources['eval.json'])
    recorder = _Recorder(Model(JUDGE, config, timeout=timeout), deadline)
    # Never resolve dataset paths supplied by inference on the operator host.
    evaluation = AnswerEvaluation.from_run(
        {**reader.manifest, 'dataset_dir': str(inputs)}, rules.answer, None, timeout,
        judge_model=recorder, targets_file=resources['targets.jsonl'])
    for trajectory in reader:
        results = evaluation.evaluate(trajectory)
        if time.monotonic() >= deadline:
            raise RegressionError('run_budget_exhausted')
        if any(row.evaluator != 'open_qa' or row.score is None for row in results):
            raise RegressionError('scoring_failed')
    public_config = {key: config[key] for key in ('model', 'temperature', 'max_tokens', 'chat_template_kwargs')
                     if key in config}
    write_json(destination, {'config': public_config, 'replies': recorder.replies})
    destination.chmod(0o444)
    return len(recorder.replies)


class _Replay:
    def __init__(self, path):
        record = read_json(path)
        self.config, self.replies = record['config'], deque(record['replies'])

    def complete(self, messages):
        if not self.replies or self.replies[0][0] != canonical(messages):
            raise RegressionError('judge_request_mismatch')
        return self.replies.popleft()[1]


def score_offline(run, dataset):
    replay = _Replay(dataset / 'judge-replies.json')
    report = evaluate_run(run, load_rules(dataset / 'eval.json'), dimension='answer', judge_models={'answer': replay})
    if replay.replies or read_json(report / 'metrics.json')['status'] != 'completed':
        raise RegressionError('scoring_failed')
    # The rootless container and host coordinator have different UIDs.
    # The host lists the directory but only reads the aggregate.
    (report / 'config.json').chmod(0o600)
    (report / 'results.jsonl').chmod(0o600)
    (report / 'metrics.json').chmod(0o644)
    report.chmod(0o755)
    return report


if __name__ == '__main__':
    score_offline(Path(sys.argv[1]), Path('/dataset'))
