"""Small, auditable concordance implementation; recurrence is the only event.

Death before recurrence is censored at death for C-index (unlike CIF Brier).
Uno uses the research cohort's reverse KM, G(t), and strictly t < tau.
Ties follow scikit-survival: an event and censor at the same time are comparable;
two same-time events are not. Risk ties within 1e-8 receive half credit.
"""
from __future__ import annotations

from .hcc_score import valid_risk


def uno_censoring_steps(endpoints):
    remaining, probability, steps = len(endpoints), 1.0, []
    for time in sorted({r['time_days'] for r in endpoints}):
        same = [r for r in endpoints if r['time_days'] == time]
        censored = sum(r['event'] != 'recurrence' for r in same)
        denominator = remaining - (len(same) - censored)
        if denominator:
            probability *= 1 - censored / denominator
        steps.append((time, probability))
        remaining -= len(same)
    return steps


def concordance(endpoints, risks, *, horizon=None, ipcw_reference=None, tau=730, tied_tol=1e-8):
    if len(endpoints) != len(risks):
        raise ValueError('endpoint/prediction length mismatch')
    times = [min(r['time_days'], horizon) if horizon is not None else r['time_days'] for r in endpoints]
    events = [r['event'] == 'recurrence' and (horizon is None or r['time_days'] < horizon) for r in endpoints]
    eligible = [e and (ipcw_reference is None or t < tau) for e, t in zip(events, times)]
    result = {'value': None, 'n': len(risks), 'events': sum(eligible),
              'comparable_pairs': 0, 'concordant': 0, 'discordant': 0, 'tied_risk': 0,
              'tied_time': 0, 'weighted_numerator': 0.0, 'weighted_denominator': 0.0,
              'reason': None}
    if not all(valid_risk(r) for r in risks):
        result['reason'] = 'missing_or_invalid_prediction'
        return result
    steps = uno_censoring_steps(ipcw_reference) if ipcw_reference is not None else []
    for i, (t, event) in enumerate(zip(times, eligible)):
        if not event:
            continue
        weight = 1.0
        if ipcw_reference is not None:
            probability = 1.0
            for at, value in steps:
                if at > t:
                    break
                probability = value
            if probability <= 0:
                result['reason'] = 'unsupported_censoring_weight'
                return result
            weight = 1.0 / probability ** 2
        for j in range(len(risks)):
            if i == j or not (times[j] > t or times[j] == t and not events[j]):
                continue
            result['comparable_pairs'] += 1
            result['tied_time'] += int(times[j] == t)
            delta = risks[i] - risks[j]
            tied = abs(delta) <= tied_tol
            result['tied_risk'] += int(tied)
            result['concordant'] += int(not tied and delta > 0)
            result['discordant'] += int(not tied and delta < 0)
            result['weighted_numerator'] += weight * (0.5 if tied else int(delta > 0))
            result['weighted_denominator'] += weight
    if result['weighted_denominator']:
        result['value'] = result['weighted_numerator'] / result['weighted_denominator']
    else:
        result['reason'] = 'no_comparable_pairs'
    return result


def all_concordance(endpoints, risks, research_endpoints):
    return {'harrell_full': concordance(endpoints, risks),
            'harrell_730': concordance(endpoints, risks, horizon=730),
            'uno_730': concordance(endpoints, risks, ipcw_reference=research_endpoints, tau=730)}
