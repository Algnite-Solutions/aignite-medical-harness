"""Case-level confidence/correctness quadrants; no model or reference access."""
import math
import statistics

QUADRANTS = (
    'high_confidence_low_accuracy', 'low_confidence_high_accuracy',
    'high_confidence_high_accuracy', 'low_confidence_low_accuracy',
)


def summarize_cases(results, method, expected=8):
    rows = []
    for result in results:
        answers = result['rows']
        labeled = [r for r in answers if type(r.get('correct')) is int and r['correct'] in (0, 1)]
        scores = [r.get('scores', {}).get(method) for r in answers]
        scores = [float(s) for s in scores if s is not None and math.isfinite(s)]
        rows.append({
            'case_id': result['case_id'], 'correct': sum(r['correct'] for r in labeled),
            'labeled': len(labeled), 'expected': expected, 'confidence_samples': len(scores),
            'observed_accuracy': sum(r['correct'] for r in labeled)/len(labeled) if labeled else None,
            'accuracy': sum(r['correct'] for r in labeled)/expected if len(labeled) == expected else None,
            'mean_confidence': statistics.mean(scores) if len(scores) == expected else None,
            'mean_available_confidence': statistics.mean(scores) if scores else None,
        })
    return rows


def quadrants(results, method, *, threshold=None, accuracy_threshold=.5):
    rows = summarize_cases(results, method)
    # Threshold uses scores only, including cases whose correctness is not yet labeled.
    values = [r['mean_confidence'] for r in rows if r['mean_confidence'] is not None]
    cutoff = threshold if threshold is not None else statistics.median(values) if values else None
    counts = dict.fromkeys(QUADRANTS, 0)
    for row in rows:
        if cutoff is None or row['mean_confidence'] is None or row['accuracy'] is None:
            row['quadrant'] = 'unassigned_missing_measurement_or_label'
            continue
        high_confidence = row['mean_confidence'] >= cutoff
        high_accuracy = row['accuracy'] >= accuracy_threshold
        name = ('high' if high_confidence else 'low')+'_confidence_'+('high' if high_accuracy else 'low')+'_accuracy'
        row['quadrant'] = name
        counts[name] += 1
    return {
        'method': method, 'confidence_threshold': cutoff, 'accuracy_threshold': accuracy_threshold,
        'threshold_rule': 'fixed' if threshold is not None else 'median of complete eight-sample case confidence means, without correctness labels',
        'ties': 'Values equal to either threshold belong to the high group; ties are never split using gold.',
        'interpretation': 'Relative score groups, not calibrated probabilities.' if threshold is None else 'Prespecified absolute threshold; probability estimates remain uncalibrated.',
        'counts': counts, 'unassigned': sum(r['quadrant'].startswith('unassigned') for r in rows),
        'cases': rows,
    }
