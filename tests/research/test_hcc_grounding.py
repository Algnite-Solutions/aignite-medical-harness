import json

import pytest

from ama.importers.hcc_source import _sha
from scripts.hcc_grounding import lock_cohorts


def put(root, relative, value):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')
    return path


def test_lock_hcc_grounding_preserves_frozen_formal_and_paired_historical_cases(tmp_path):
    source, archive = tmp_path / 'source', tmp_path / 'archive'
    ids = [f'hcc-{number:024x}' for number in range(85)]
    split = {'validation_ids': ids, 'previous17_ids': ids[:17], 'smoke_id': ids[0]}
    put(source, 'split-lock.json', split)
    cohort = put(source, 'research/cohort.jsonl', {'cohort_fixture': True})
    files = {'research/cohort.jsonl': _sha(cohort)}
    for episode in ids[:17]:
        target_name = f'research/targets/{episode}.json'
        files[target_name] = _sha(put(source, target_name, {'id': episode}))
        for condition in ('paper_code', 'target_only'):
            run = archive / condition / episode
            put(run, 'manifest.json', {'episode_ids': [episode]})
            put(run, 'research/job/sealed/identity.json', {'episode_id': episode})
            staged = run / 'research/job/input'
            target = put(staged, 'cohort/target.json', {'id': episode})
            inputs = {'cohort/target.json': _sha(target)}
            if condition == 'paper_code':
                ref = put(staged, 'cohort/reference-paper.txt', {'paper_fixture': True})
                inputs['cohort/reference-paper.txt'] = _sha(ref)
                inputs['cohort/cohort.jsonl'] = _sha(put(staged, 'cohort/cohort.jsonl', {'cohort_fixture': True}))
            put(staged, 'bundle.json', {'files': inputs})
    put(source, 'data-lock.json', {'validation_ids': ids, 'research_count': 369, 'files': files})
    lock, references = lock_cohorts(source, archive)
    assert [case['episode'] for case in lock['formal']] == ids[17:20]
    assert {(case['episode'], case['condition']) for case in lock['historical']} == {
        (episode, condition) for episode in ids[:17] for condition in ('paper_code', 'target_only')
    }
    assert lock['reference_hashes'] == {'paper.txt': _sha(references['paper.txt'])}
    put(archive / 'target_only' / ids[0], 'research/job/input/cohort/target.json', {'id': ids[1]})
    with pytest.raises(ValueError, match='input hash/path drift'):
        lock_cohorts(source, archive)
