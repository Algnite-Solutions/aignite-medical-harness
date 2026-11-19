"""Selection and resume invariants for the real-API case-study controller."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_search_case_studies_parallel as P


NAMES = ['00_plain_d0', '01_semantic_d1', '02_semantic_d2', '03_evidence_d1',
         '04_evidence_d2', '05_oracle_d1', '06_oracle_d2']


def rows(scores):
    return [{'condition': {'name': n}, 'report': {'status': 'completed'},
             'judge': {'status': 'judged', 'score': scores[i]}} for i, n in enumerate(NAMES)]


def test_selection_preserves_all_seven_outcomes_and_does_not_require_every_search_to_win():
    assert P.eligibility(rows([0, 1, 0, 0, 0, 1, 0])) == (True, False)
    assert P.eligibility(rows([0, 0, 1, 0, 0, 0, 1])) == (True, True)
    assert P.eligibility(rows([1, 1, 1, 1, 1, 1, 1])) == (False, False)
    assert P.eligibility(rows([0, 0, 0, 0, 0, 1, 1])) == (False, False)
    assert P.eligibility(rows([0, 1, 1, 1, 1, 0, 0])) == (False, False)
    assert P.eligibility(rows([0, 1, 1, 1, 1, 1, 1])[:-1]) == (False, False)


def test_nearly_complete_case_is_scheduled_before_expanding_new_comparisons():
    ready = [('new', '00_plain_d0'), ('partial', '02_semantic_d2'), ('nearly_done', '06_oracle_d2')]
    records = {'new': {}, 'partial': {'baseline': {}}, 'nearly_done': {str(n): {} for n in range(6)}}
    assert P.prioritize_ready(ready, records, ['new', 'partial', 'nearly_done']) == ready[::-1]


def test_resumes_exact_existing_run_and_dispatches_independent_conditions_concurrently(tmp_path, monkeypatch):
    cid = 'medthink-test-000007'
    folder = tmp_path / 'cases' / cid
    folder.mkdir(parents=True)
    desktop = tmp_path / 'desktop'
    desktop.mkdir()
    conditions = [{'name': n, 'metric': 'semantic_concentration', 'depth': int(n[-1])} for n in NAMES]
    plan = {'api_base': 'http://fixture', 'trajectory_concurrency': 3, 'conditions': conditions,
            'candidate_case_numbers': [7], 'target_selected_cases': 1, 'desktop': str(desktop),
            'ui_defaults': {}, 'selection': 'illustrative'}
    P.S.save(tmp_path / 'plan.json', plan)
    initial = {'id': 'existing', 'case_id': cid, 'status': 'running', '_case_study_api_base': 'http://fixture'}
    P.S.save(folder / '00_plain_d0_launch.json', initial)
    runs = {'existing': dict(initial)}
    posts = []
    active_counts = []

    def api(path, payload=None, *, base=None):
        if path.startswith('/api/medthink/cases/'):
            return {'id': cid}
        if payload is not None:
            key = 'new-' + str(len(posts))
            report = {'id': key, 'case_id': cid, 'status': 'running', 'metric': payload['metric'], 'depth': payload['depth']}
            runs[key] = report
            posts.append(payload)
            active_counts.append(sum(r['status'] == 'running' for r in runs.values()))
            return dict(report)
        if path == '/api/search/runs':
            return {'runs': list(runs.values())}
        key = path.split('/')[-1].split('?')[0]
        runs[key].update(status='completed', prediction='wrong' if key == 'existing' else 'correct')
        return {'report': dict(runs[key])}

    monkeypatch.setattr(P.S, 'api', api)
    monkeypatch.setattr(P.S, 'judge', lambda root, report, case: {'status': 'judged', 'score': int(report['prediction'] == 'correct')})
    monkeypatch.setattr(P, 'export_case', lambda root, plan, case, records:
                        {'case_id': case, 'selected': False, 'records': records, 'exports': []})
    import validate_search_case_studies
    monkeypatch.setattr(validate_search_case_studies, 'validate', lambda *args: {'test': True})
    original_sleep = time.sleep
    monkeypatch.setattr(P.time, 'sleep', lambda _: original_sleep(.001))
    monkeypatch.setattr(P, 'STOP', False)
    P.execute(tmp_path)
    assert len(posts) == 6  # The saved baseline is never submitted again.
    assert max(active_counts) == 3
    assert len(json.loads((tmp_path / 'case_results.json').read_text())[0]['records']) == 7
    assert json.loads((folder / '00_plain_d0.json').read_text())['report']['id'] == 'existing'
