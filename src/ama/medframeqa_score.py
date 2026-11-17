"""MedFrameQA exact-label scoring and output validity metrics."""
import string


def score_medframeqa(dataset, decisions, *, histories=None):
    """Exact labels only; missing/conflicting submissions stay in the denominator."""
    from .scorer import _rate
    per = {}
    correct = valid = strict = total = 0
    for ep in dataset.episodes:
        target = dataset.targets.get(ep.id)
        turns = []
        for turn in ep.turns:
            gold = target.turns.get(turn.id) if target else None
            if (not gold or gold.get('labels') not in [list(string.ascii_uppercase[:n]) for n in range(2, 27)]
                    or gold.get('answer') not in gold['labels']):
                raise ValueError(f'invalid MedFrameQA reference: {ep.id}/{turn.id}')
            rows = [r for r in decisions.get(ep.id, []) if r.get('turn_id') == turn.id]
            row = rows[0] if len(rows) == 1 else {}
            decision = row.get('decision') or {}
            answer = decision.get('answer') if isinstance(decision, dict) else None
            is_valid = isinstance(answer, str) and answer in gold['labels']
            hit = is_valid and answer == gold['answer']
            compliant = (row.get('output_validation') or {}).get('strict_compliance') is True
            total += 1; valid += is_valid; correct += hit; strict += compliant
            turns.append({'turn_id': turn.id, 'correct': bool(hit), 'valid_answer': is_valid, 'strict_output_compliance': compliant})
        per[ep.id] = {'turns': turns}
    return {'scorer': 'medframeqa_v1', 'per_episode': per, 'aggregate': {
        'answer_accuracy': _rate(correct, total), 'valid_answer_rate': _rate(valid, total),
        'strict_output_compliance': _rate(strict, total)}}
