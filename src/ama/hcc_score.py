"""Fixed-cohort, audit-only day-730 competing-risk scoring.

The censoring distribution is fitted once on the research cohort at import time.
Validation outcomes never contribute to its fit. Historical v1 scores used a
per-patient leave-one-out distribution and are not numerically interchangeable.
"""
import math

from .data import Dataset

SCORER = 'hcc_recurrence_cif730_holdout_audit_v2'


def censor_survival(pool, horizon=730):
    """Reverse KM: remove observed events before same-time censoring."""
    at_risk, survival, steps = len(pool), 1.0, []
    for time in sorted({r['time_days'] for r in pool if r['time_days'] <= horizon}):
        same = [r for r in pool if r['time_days'] == time]
        censored = sum(r['event'] == 'censored' for r in same)
        denominator = at_risk - (len(same) - censored)
        if denominator > 0:
            survival *= 1 - censored / denominator
        steps.append([time, survival])
        at_risk -= len(same)
    return steps


def censor_probability(steps, time):
    """G(t-), preserving the archived scorer's horizon and tie convention."""
    value = 1.0
    for at, survival in steps:
        if at >= time:
            break
        value = survival
    return value


def valid_risk(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def score_hcc(dataset: Dataset, decisions: dict, *, histories=None):
    from .scorer import expected_rows, _rate
    rules = dataset.eval_config.rules if dataset.eval_config else {}
    if (rules.get('protocol') != 'hcc-fixed85-research369-v2'
            or rules.get('horizon_days') != 730 or not rules.get('research_count')):
        raise ValueError('fixed research-cohort scoring rules required')
    steps = rules.get('censoring_steps')
    if not isinstance(steps, list):
        raise ValueError('frozen censoring distribution required')
    last_time, last_probability = 0, 1.0
    for step in steps:
        if (not isinstance(step, list) or len(step) != 2
                or type(step[0]) not in (int, float) or not math.isfinite(step[0])
                or not last_time < step[0] <= 730 or not valid_risk(step[1])
                or step[1] > last_probability):
            raise ValueError('invalid frozen censoring distribution')
        last_time, last_probability = step
    allowed = set(rules.get('validation_ids', []))
    if any(ep.id not in allowed or ep.id not in dataset.targets for ep in dataset.episodes):
        raise ValueError('episode outside frozen validation cohort or missing target')
    per, completed, known, unsupported, weighted, weight_sum = {}, 0, 0, 0, 0.0, 0.0
    correct, classified = 0, 0
    for ep in dataset.episodes:
        rows = expected_rows(ep, decisions)
        if len(rows) != 1 or rows[0]['turn_id'] != 't1':
            raise ValueError('HCC requires one t1 prediction per patient')
        answer = (rows[0].get('decision') or {}).get('answer')
        risk = answer.get('risk_730d') if isinstance(answer, dict) else None
        valid = valid_risk(risk)
        completed += int(valid)
        target = dataset.targets[ep.id].turns['t1']
        endpoint = target['endpoint']
        event, time, y = endpoint['event'], endpoint['time_days'], endpoint['outcome_730d']
        if y is None:
            weight = 0.0
        else:
            at = time if event in ('recurrence', 'competing_death') and time <= 730 else 730
            support = censor_probability(steps, at)
            weight = 1 / support if support > 0 else None
        unsupported += int(weight is None)
        contribution = weight * (risk - y) ** 2 if valid and y is not None and weight is not None else None
        if contribution is not None:
            weighted += contribution
            weight_sum += weight
            known += 1
        if valid and y is not None:
            classified += 1
            correct += int((risk >= .5) == y)
        per[ep.id] = {'prediction_valid': valid, 'known_outcome': y is not None,
            'risk_730d': risk if valid else None, 'outcome_730d': y,
            'event': event, 'time_days': time, 'weight': weight,
            'ipcw_brier_contribution': contribution, 'sequence_count': target['sequence_count']}
    n = len(dataset.episodes)
    return {'scorer': SCORER, 'per_episode': per, 'aggregate': {
        'endpoint_status': 'audit_pending', 'formal_medical_score': None,
        'completion': _rate(completed, n), 'known_outcome_scored': _rate(known, n),
        'audit_ipcw_brier': weighted / n if n and completed == n and not unsupported and known else None,
        'insufficient_known_outcomes': known == 0, 'unsupported_censoring_weights': unsupported,
        'audit_weighted_observations': weight_sum,
        'known_outcome_accuracy_at_0_5': correct / classified if classified else None,
        'comparison_identity': {key: rules[key] for key in
            ('protocol', 'split_sha256', 'research_sha256', 'research_count')},
    }}
