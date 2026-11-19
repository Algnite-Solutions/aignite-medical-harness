"""Read-only current MedThink selection results and frozen-pool controls."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / 'runs/analyses' / ('medthink_selection_status_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
ROOT.mkdir(parents=True, exist_ok=False)
JUDGE = Path((REPO / 'runs/evaluations/medthink_qwen35_judge_latest.txt').read_text().strip())
STUDY = REPO / 'runs/experiments/medthink50_search_depth123_20261025_180257'
paths = [JUDGE / 'summary.json', JUDGE / 'results.json', STUDY / 'analysis/summary.json', STUDY / 'plan.json']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources = {str(p): sha(p) for p in paths}
summary, rows, original, plan = [json.loads(p.read_text()) for p in paths]
sys.path.insert(0, str(REPO / 'search-depth'))
from metrics_v2 import normalize_answer

case_ids = sorted({r['case_id'] for r in rows})
assert len(case_ids) == 50
groups = {}
for g in summary['groups']:
    group = g['group']
    rr = [r for r in rows if r['group'] == group]
    expected = 50 if group.startswith('search/') else 400
    assert len(rr) == expected
    by = {c: [r for r in rr if r['case_id'] == c] for c in case_ids}
    values = [sum(r['score'] for r in by[c]) / len(by[c]) for c in case_ids]
    groups[group] = {'n': len(rr), 'accepted_diagnoses': sum(r['score'] for r in rr),
                     'qwen_judge_acceptance': float(np.mean(values)),
                     'token_f1': g['mean_original_f1'], 'counts': g['counts'], 'case_values': values}
base = np.array(groups['full_tools']['case_values'])
rng = np.random.default_rng(20261026)
resamples = rng.integers(0, 50, (20000, 50))
for name, g in groups.items():
    if name.startswith('search/'):
        delta = np.array(g['case_values']) - base
        g['difference_vs_full_tools_avg8'] = float(delta.mean())
        g['paired_case_bootstrap_95_ci'] = np.quantile(delta[resamples].mean(axis=1), [.025, .975]).tolist()
        metric, depth = name.split('/')[1:]
        prev = next(x for x in original['groups'] if x['metric'] == metric and x['depth'] == int(depth[-1]))
        g['mean_api_requests_per_case'] = prev['mean_model_requests']
        g['mean_total_tokens_per_case'] = prev['mean_total_tokens']

controls = {}
for group in ['full_tools', 'without_pubmed', 'direct_vlm']:
    rr = [r for r in rows if r['group'] == group]
    outcomes = []
    for cid in case_ids:
        candidates = [r for r in rr if r['case_id'] == cid]
        assert len(candidates) == 8
        valid = [r for r in candidates if r['prediction'] and not r['original_failure']]
        modes = Counter(normalize_answer(r['prediction']) for r in valid)
        max_frequency = max(modes.values(), default=0)
        mode_candidates = [r for r in valid if modes[normalize_answer(r['prediction'])] == max_frequency]
        outcomes.append({'case_id': cid, 'random_one_expected_score': sum(r['score'] for r in candidates) / 8,
                         'random_valid_expected_score': sum(r['score'] for r in valid) / len(valid) if valid else 0,
                         'literal_mode_expected_score_uniform_ties': sum(r['score'] for r in mode_candidates) / len(mode_candidates) if mode_candidates else 0,
                         'observed_oracle_best_of_8': int(any(r['score'] for r in candidates)),
                         'valid_candidates': len(valid), 'max_literal_frequency': max_frequency,
                         'modal_candidate_count': len(mode_candidates)})
    fields = ['random_one_expected_score', 'random_valid_expected_score',
              'literal_mode_expected_score_uniform_ties', 'observed_oracle_best_of_8']
    controls[group] = {'cases': 50, 'candidates_per_case': 8,
                       **{f: sum(r[f] for r in outcomes) / 50 for f in fields},
                       'cases_with_at_least_one_accepted_candidate': sum(r['observed_oracle_best_of_8'] for r in outcomes),
                       'per_case': outcomes}
result = {'created_at': datetime.now(timezone.utc).isoformat(), 'case_ids': case_ids,
          'groups': groups, 'frozen_existing_pool_controls': controls,
          'search_configuration': {'settings': plan['settings'], 'tools': plan['tools']},
          'limitations': ['Qwen reference-guided self-judge acceptance is not clinician-adjudicated clinical accuracy.',
                         'Original output failures, judge failures and needs_review retain zero under the frozen rule.',
                         'Search has one trajectory per case; baseline averages eight independent trajectories per case.',
                         'Old 450 search uses literal concentration, four candidates and 32 probes, not the new semantic/8x8/terminal-anchor configuration.',
                         'Frozen-pool literal mode and random controls have no new generation and do not constitute an online random-search control.',
                         'Oracle best-of-eight consults reference-guided labels only for this diagnostic bound; it is not deployable and depends on label completeness/quality.',
                         'Search comparison intervals are exploratory, case-bootstrap intervals without multiple-comparison adjustment.',
                         'Hardware/outage history and budgets differ; no causal claim or equal-compute performance comparison.',
                         'These first 50 test cases have been repeatedly inspected and are development data for future selector tuning.'],
          'new_model_calls': 0, 'original_outputs_modified': False}
assert all(sha(Path(p)) == h for p, h in sources.items())
(ROOT / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
(ROOT / 'source_checksums.json').write_text(json.dumps(sources, indent=2) + '\n')
shutil.copy2(__file__, ROOT / 'analysis_source.py')
(ROOT / 'checksums.json').write_text(json.dumps({p.name: sha(p) for p in ROOT.iterdir() if p.is_file()}, indent=2) + '\n')
(REPO / 'runs/analyses/medthink_selection_status_latest.txt').write_text(str(ROOT) + '\n')
print('OUTPUT', ROOT)
for group, g in groups.items():
    print(group, json.dumps({k: v for k, v in g.items() if k != 'case_values'}))
for group, g in controls.items():
    print('CONTROLS', group, json.dumps({k: v for k, v in g.items() if k != 'per_case'}))
