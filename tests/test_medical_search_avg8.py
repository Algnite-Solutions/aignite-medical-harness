"""Verify cohort selection and avg@8 denominator without model calls."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('avg8', Path(__file__).parents[1] / 'scripts/medical_search_avg8.py')
avg8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(avg8)


def test_cohort_is_balanced_and_uses_existing_order(tmp_path):
    episodes, targets = [], []
    for d in avg8.DISEASES:
        for i in range(3):
            case = f'{d}-{i}'
            episodes.append({'id': case})
            targets.append({'id': case, 'turns': {'t1': {'answer': {'diagnosis': d}}}})
    for name, rows in [('episodes', episodes), ('targets', targets)]:
        (tmp_path / f'{name}.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    assert avg8.balanced_cohort(tmp_path) == [f'{d}-{i}' for d in avg8.DISEASES for i in range(2)]


def test_avg8_counts_every_sample_and_failure_not_pass_at_8(tmp_path):
    manifest = {'models': ['test'], 'repetitions': 8, 'episode_ids': ['case'], 'expected_runs': 16}
    for rep in range(1, 9):
        path = tmp_path / 'test' / f'rep-{rep:02}'
        path.mkdir(parents=True)
        row = {'termination': 'completed' if rep != 8 else 'api_error',
               'metrics': {'diagnosis_accuracy_auto': {'num': int(rep == 1)}}}
        (path / 'progress.json').write_text(json.dumps({'case/baseline': row, 'case/search': row}))
    report = avg8.aggregate(tmp_path, manifest)
    assert report['finished'] and not report['all_completed']
    assert report['attempted'] == 16 and report['completed'] == 14
    arm = report['models']['test']['search']
    assert arm['avg_at_8'] == 1 / 8 and arm['failed'] == 1
    assert arm['cases']['case']['avg_at_8'] == 1 / 8
    assert arm['accuracy_observed_completed'] == 1 / 7
    (tmp_path / 'test/rep-08/progress.json').unlink()
    report = avg8.aggregate(tmp_path, manifest)
    assert not report['finished']
    assert report['models']['test']['search']['avg_at_8'] is None
