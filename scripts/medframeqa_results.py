"""Read-only snapshot reporting for MedFrameQA onboarding; never calls a model.

Completed-case results are interim; comparisons use a shared completed cohort.
Final standard eval remains the native experiment's complete-summary/merged run.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from ama.data import load_dataset
from ama.importers.medframeqa import cohort_identity
from ama.regression.inputs import digest as _sha_file
from ama.recorder import write_json as _write_json
from ama.model import content
from ama.runner import render, run_protocol
from ama.scorer import REGISTRY


def snapshot(root: Path):
    root = root.resolve()
    lock = json.loads((root / 'cohort.json').read_text())
    if lock['source_identity'] != cohort_identity(root / 'dataset'):
        raise ValueError('frozen source drift')
    dataset = load_dataset(root / 'dataset', with_targets=True)
    expected = lock['episode_ids']
    batches = {p.parent.name: json.loads(p.read_text()) for p in sorted((root / 'runs').glob('*/batch.json'))}
    all_rows, all_histories, checks = {}, {}, {}
    for alias, batch in batches.items():
        if batch['episode_ids'] != expected or batch['settings']['cohort_sha256'] != _sha_file(root / 'cohort.json'):
            raise ValueError('different cohort')
        runtime = root / 'runs' / alias / 'runtime'
        visible = load_dataset(runtime)
        system, _ = run_protocol(visible)
        rows, histories, calls = {}, {}, 0
        for eid, native in batch['runs'].items():
            path = Path(native)
            manifest = json.loads((path / 'manifest.json').read_text())
            if (manifest['episode_ids'] != [eid] or manifest['max_calls'] != 1
                    or manifest['output_contract_version'] != 3 or manifest['model'] != alias
                    or manifest['model_config'] != batch['settings']['model_config']):
                raise ValueError('native run identity differs')
            if manifest['termination'] == 'running':
                raise ValueError('recorded run not terminal')
            saved = [json.loads(line) for line in (path / 'decisions.jsonl').read_text().splitlines() if line.strip()]
            if len(saved) != 1 or saved[0]['episode_id'] != eid or saved[0]['turn_id'] != 't1':
                raise ValueError('invalid native coverage')
            history = json.loads((path / 'messages.json').read_text())[eid]
            turn = visible.select(episode_id=eid)[0].turns[0]
            message = render(turn, runtime)
            message.append('Currently citeable evidence IDs: ' + json.dumps(sorted(ev.id for ev in turn.evidence)))
            if history[:2] != [{'role': 'system', 'content': system},
                               {'role': 'user', 'content': content(message)}]:
                raise ValueError('actual system/question/options/image order differs')
            rows[eid] = saved
            histories[eid] = history
            calls += saved[0]['model_calls']
        for name, sha in lock['source_identity'].items():
            if name.startswith('artifacts/') and _sha_file(runtime / name) != sha:
                raise ValueError('model image bytes differ')
        all_rows[alias], all_histories[alias] = rows, histories
        checks[alias] = {'native_coverage': True, 'initial_messages_match': True,
                         'image_bytes_match': True, 'model_calls': calls}
    common = [eid for eid in expected if all(eid in rows for rows in all_rows.values())] if all_rows else []
    def score(ids, rows, histories):
        subset = load_dataset(root / 'dataset', with_targets=True)
        subset.episodes = [subset.select(episode_id=eid)[0] for eid in ids]
        return REGISTRY[dataset.eval_config.scorer](subset, rows, histories=histories)['aggregate']
    models = []
    for alias, rows in all_rows.items():
        ids = [eid for eid in expected if eid in rows]
        models.append({'model': alias, 'batch_status': batches[alias]['status'],
            'completed': len(ids), 'planned': len(expected), 'is_final': len(ids) == len(expected),
            'completed_case_metrics': score(ids, rows, all_histories[alias]),
            'common_case_metrics': score(common, rows, all_histories[alias]),
            'terminations': dict(Counter(row['termination'] for values in rows.values() for row in values)),
            'errors': dict(Counter(row.get('error') for values in rows.values() for row in values if row.get('error'))),
            'audit': checks[alias]})
    return {'schema': 'ama-medframeqa-progress-v1', 'captured_at_utc': datetime.now(timezone.utc).isoformat(),
            'cohort_sha256': _sha_file(root / 'cohort.json'), 'planned_per_model': len(expected),
            'common_completed_count': len(common), 'models': models,
            'caveat': 'Incomplete cases are not included in completed-case interim rates; no final200 score or reproduction rate is claimed. Invalid terminal outputs remain in denominators.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    _write_json(args.out, snapshot(args.root))
    print(args.out)


if __name__ == '__main__': main()
