#!/usr/bin/env python3
"""Compare frozen saved MedThink results without requesting model completions."""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import shutil
import socket
import statistics

GROUPS = ('direct_vlm', 'full_tools', 'without_pubmed')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile(values, p):
    values = sorted(values)
    h = (len(values) - 1) * p
    lo = int(h)
    return values[lo] + (values[min(lo + 1, len(values) - 1)] - values[lo]) * (h - lo)


def paired(groups, first, second, keys, bootstrap=True):
    keys = sorted(keys)
    if not keys:
        return None
    first_scores = [groups[first][key]['f1'] for key in keys]
    second_scores = [groups[second][key]['f1'] for key in keys]
    deltas = [x - y for x, y in zip(first_scores, second_scores)]
    by_case = defaultdict(list)
    for key, delta in zip(keys, deltas):
        by_case[key[0]].append(delta)
    means = [statistics.mean(x) for x in by_case.values()]
    result = {
        'first': first, 'second': second, 'paired_runs': len(keys), 'cases': len(by_case),
        'first_mean_f1': statistics.mean(first_scores),
        'second_mean_f1': statistics.mean(second_scores),
        'difference': statistics.mean(deltas),
        'higher_runs': sum(x > 1e-12 for x in deltas),
        'lower_runs': sum(x < -1e-12 for x in deltas),
        'equal_runs': sum(abs(x) <= 1e-12 for x in deltas),
        'higher_cases': sum(x > 1e-12 for x in means),
        'lower_cases': sum(x < -1e-12 for x in means),
        'equal_cases': sum(abs(x) <= 1e-12 for x in means),
    }
    if bootstrap:
        rng = random.Random(20261023)
        clusters = [(sum(x), len(x)) for _, x in sorted(by_case.items())]
        draws = []
        for _ in range(20000):
            selected = rng.choices(clusters, k=len(clusters))
            draws.append(sum(x[0] for x in selected) / sum(x[1] for x in selected))
        result['case_cluster_bootstrap_95_ci'] = [quantile(draws, .025), quantile(draws, .975)]
    return result


def analyze(agent, direct, out):
    scoring = Path((agent / 'rescoring/latest.txt').read_text().strip())
    assert sha(scoring / 'frozen_scoring.py') == sha(direct / 'frozen_scoring.py')
    spec = importlib.util.spec_from_file_location('three_arm_frozen_score', direct / 'frozen_scoring.py')
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    rows = json.loads((scoring / 'results.json').read_text()) + json.loads((direct / 'results.json').read_text())
    groups = {g: {} for g in GROUPS}
    sources = {}
    for row in rows:
        group = row['group']
        key = (row['case_id'], row['repeat'])
        assert key not in groups[group]
        groups[group][key] = row
        path = (direct / 'cases' / key[0] / f'repeat-{key[1]:02d}' / 'result.json' if group == 'direct_vlm'
                else agent / row['rescoring']['source_result'])
        digest = sha(path)
        assert digest == path.with_name('result.sha256').read_text().strip()
        source = json.loads(path.read_text())
        score = frozen.score({'answer': source.get('answer'), 'status': source['status'],
                              'error': source.get('error'),
                              'reference': {'correct_answer_text': source['reference']}})
        assert math.isclose(score['f1'], row['f1'], abs_tol=1e-15)
        assert score['prediction'] == row['prediction'] and score['failure'] == row['failure']
        sources[str(path)] = digest
    keys = set(groups['direct_vlm'])
    assert len(keys) == 400 and all(set(g) == keys for g in groups.values())
    counts = Counter(key[0] for key in keys)
    assert len(counts) == 50 and set(counts.values()) == {8}
    for key in keys:
        assert len({groups[g][key]['reference'] for g in GROUPS}) == 1

    cases, matched = [], []
    for case in sorted(counts):
        record = {'case_id': case, 'reference': groups['direct_vlm'][(case, 1)]['reference']}
        for group in GROUPS:
            record[group] = statistics.mean(groups[group][(case, i)]['f1'] for i in range(1, 9))
        record['direct_minus_full'] = record['direct_vlm'] - record['full_tools']
        record['full_minus_without'] = record['full_tools'] - record['without_pubmed']
        cases.append(record)
    for key in sorted(keys):
        record = {'case_id': key[0], 'repeat': key[1], 'reference': groups['direct_vlm'][key]['reference']}
        for group in GROUPS:
            row = groups[group][key]
            record[group] = {k: row.get(k) for k in ['f1', 'prediction', 'failure', 'error']}
        matched.append(record)

    arms = {}
    for group in GROUPS:
        rr = list(groups[group].values())
        means = [case[group] for case in cases]
        valid = [r for r in rr if r['failure'] is None]
        calls = sum((Counter(r['attempts'][-1].get('tool_calls', {})) for r in rr), Counter())
        intervals = [('zero', lambda x: x == 0), ('(0,.05]', lambda x: 0 < x <= .05),
                     ('(.05,.1]', lambda x: .05 < x <= .1), ('(.1,.25]', lambda x: .1 < x <= .25),
                     ('(.25,.5]', lambda x: .25 < x <= .5), ('(.5,1]', lambda x: x > .5)]
        arms[group] = {
            'completed': 400, 'avg_at_8_f1': statistics.mean(means),
            'case_avg8_quantiles': {str(p): quantile(means, p) for p in [0, .25, .5, .75, .9, 1]},
            'case_avg8_bins': {name: sum(test(x) for x in means) for name, test in intervals},
            'all_eight_zero_cases': sum(x == 0 for x in means),
            'nonzero_runs': sum(r['f1'] > 0 for r in rr),
            'token_f1_equals_one_runs': sum(r['f1'] == 1 for r in rr),
            'failures': dict(Counter(r['failure'] for r in rr if r['failure'])),
            'failed_errors': dict(Counter(r['error'] for r in rr if r['failure'] == 'failed')),
            'scorable_runs': len(valid),
            'scorable_only_mean_f1_not_avg8': statistics.mean(r['f1'] for r in valid),
            'last_attempt_tool_calls': dict(calls),
        }
    comparisons = [paired(groups, a, b, keys) for a, b in [
        ('direct_vlm', 'full_tools'), ('direct_vlm', 'without_pubmed'), ('full_tools', 'without_pubmed')]]
    pubmed_keys = {key for key, r in groups['full_tools'].items()
                   if r['attempts'][-1].get('tool_calls', {}).get('pubmed_search')}
    common_valid = {key for key in keys if all(groups[g][key]['failure'] is None for g in GROUPS)}
    old_full = json.loads((agent / 'execution_revisions/four_replicas_20261023_155754/manifest.json').read_text())['preserved_results']
    h20_keys = {key for key in keys
                if ':1800' not in groups['direct_vlm'][key]['attempts'][-1]['endpoint']
                and groups['full_tools'][key]['rescoring']['source_result'] not in old_full}
    top = {}
    for name, field, reverse in [('direct_gains', 'direct_minus_full', True),
                                  ('direct_losses', 'direct_minus_full', False),
                                  ('pubmed_gains', 'full_minus_without', True),
                                  ('pubmed_losses', 'full_minus_without', False)]:
        top[name] = sorted(cases, key=lambda r: r[field], reverse=reverse)[:6]
    missing = [r for r in groups['direct_vlm'].values() if r['failure'] == 'missing_final_diagnosis']
    format_audit = {
        'missing_final_diagnosis_runs': len(missing),
        'with_explicit_final_diagnosis_label': sum(bool(re.search(r'final\s+diagnos', r.get('answer') or '', re.I)) for r in missing),
        'evidence': [{'case_id': r['case_id'], 'repeat': r['repeat'], 'reference': r['reference'],
                      'answer_start': (r.get('answer') or '')[:500],
                      'has_nonempty_body': bool((r.get('answer') or '').strip())} for r in missing],
        'scores_changed': False,
        'note': 'Missing the required explicit field is scored zero by the agreed rule. A diagnosis in prose is not automatically extracted.'}
    summary = {
        'created_at': datetime.now(timezone.utc).isoformat(),
        'arms': arms, 'paired_comparisons': comparisons,
        'bootstrap': {'unit': '50 cases; retain eight paired repeats together', 'resamples': 20000, 'seed': 20261023},
        'final_attempt_pubmed_use': {'runs': len(pubmed_keys), 'not_used_runs': len(keys - pubmed_keys),
            'called_subset': paired(groups, 'full_tools', 'without_pubmed', pubmed_keys),
            'not_called_subset': paired(groups, 'full_tools', 'without_pubmed', keys - pubmed_keys)},
        'all_three_scorable_subset': {'runs': len(common_valid), 'comparisons': [
            paired(groups, a, b, common_valid) for a, b in [('direct_vlm', 'full_tools'), ('full_tools', 'without_pubmed')]]},
        'all_three_h20_tp1_subset': {'runs': len(h20_keys), 'comparisons': [
            paired(groups, a, b, h20_keys) for a, b in [('direct_vlm', 'full_tools'), ('full_tools', 'without_pubmed')]]},
        'largest_case_differences': top,
        'format_audit': {k: v for k, v in format_audit.items() if k != 'evidence'},
        'caveats': ['This is diagnosis token F1, not clinical diagnosis accuracy; synonyms, abbreviations and specificity change overlap.',
            'A full_tools assignment does not mean PubMed was called; use is self-selected, with no shared RNG seed across paired repeat indices.',
            'Direct VLM receives original images in one completion with a different system prompt; Agent receives IDs and tool observations. These are different workflows.',
            'Hardware changed during collection (H20 TP1, A100 TP2, H20 TP1 for direct VLM; early full_tools TP2 then TP1). The restricted H20 subset remains descriptive.',
            'Predeclared failures stay zero. All results and diagnosis extraction rules remain unchanged.'],
        'model_calls': 0, 'network_access': False, 'original_results_modified': False,
        'original_results_sha256_verified': len(sources),
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [('summary.json', summary), ('per_case.json', cases), ('matched_results.json', matched),
                       ('format_audit.json', format_audit), ('source_checksums.json', sources)]:
        (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    with (out / 'per_case.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    shutil.copy2(__file__, out / 'analysis_source.py')
    assert all(sha(Path(path)) == digest for path, digest in sources.items())
    (out / 'checksums.json').write_text(json.dumps({p.name: sha(p) for p in out.iterdir() if p.is_file()}, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agent', type=Path, required=True)
    parser.add_argument('--direct', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    def deny_network(*args, **kwargs):
        raise RuntimeError('Network is disabled for this saved-result analysis')
    socket.socket = deny_network
    socket.create_connection = deny_network
    summary = analyze(args.agent.resolve(), args.direct.resolve(), args.out.resolve())
    print(json.dumps({'out': str(args.out.resolve()), 'arms': summary['arms'],
                      'paired_comparisons': summary['paired_comparisons'],
                      'pubmed_subset': summary['final_attempt_pubmed_use'],
                      'all_three_scorable_subset': summary['all_three_scorable_subset'],
                      'all_three_h20_tp1_subset': summary['all_three_h20_tp1_subset']}, indent=2))


if __name__ == '__main__':
    main()
