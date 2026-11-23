"""Lock HCC Grounding cohorts from the frozen source and the archived AMA runs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from ama.hcc_dataset import checked_file, prepare_case
from ama.importers.hcc_source import _sha
from ama.recorder import write_json


def lock_cohorts(source, archive):
    data_path, split_path = source / 'data-lock.json', source / 'split-lock.json'
    data = json.loads(data_path.read_bytes())
    split = json.loads(split_path.read_bytes())
    validation = split['validation_ids']
    if (validation != data['validation_ids'] or len(set(validation)) != 85
            or data['research_count'] != 369):
        raise ValueError('unexpected HCC data or split lock')
    counts = defaultdict(set)
    cases = []
    reference_hashes = None
    reference_files = {}
    for manifest in sorted(archive.rglob('manifest.json')):
        run = manifest.parent
        identities = list((run / 'research').glob('*/sealed/identity.json'))
        if len(identities) != 1:
            raise ValueError('expected one sealed research job per archived AMA run')
        identity = json.loads(identities[0].read_bytes())
        episode = identity['episode_id']
        staged = identities[0].parents[1] / 'input'
        files = json.loads((staged / 'bundle.json').read_bytes())['files']
        target = f'research/targets/{episode}.json'
        if episode not in validation or files.get('cohort/target.json') != data['files'][target]:
            raise ValueError('archived HCC target differs from the locked source')
        checked_file(staged, 'cohort/target.json', files)
        references = {name.removeprefix('cohort/reference-'): sha for name, sha in files.items()
                      if name.startswith('cohort/reference-')}
        if references:
            condition = 'paper_code'
            if files.get('cohort/cohort.jsonl') != data['files']['research/cohort.jsonl']:
                raise ValueError('archived HCC research cohort differs from the locked source')
            checked_file(staged, 'cohort/cohort.jsonl', files)
            if reference_hashes is not None and references != reference_hashes:
                raise ValueError('archived HCC reference bundle varies across runs')
            reference_hashes = references
            for name in references:
                if not name or Path(name).name != name or name.startswith('.'):
                    raise ValueError('invalid archived reference filename')
                reference_files[name] = checked_file(staged, 'cohort/reference-' + name, files)
        else:
            condition = 'target_only'
            if 'cohort/cohort.jsonl' in files:
                raise ValueError('ambiguous archived HCC condition')
        if condition in counts[episode]:
            raise ValueError('duplicate historical HCC case and condition')
        counts[episode].add(condition)
        cases.append({'episode': episode, 'condition': condition, 'archive': run.relative_to(archive).as_posix()})
    previous = set(split['previous17_ids'])
    if (len(cases) != 34 or len(previous) != 17 or set(counts) != previous
            or any(group != {'target_only', 'paper_code'} for group in counts.values())):
        raise ValueError('archive does not match the frozen paired 17-case cohort')
    excluded = previous | {split['smoke_id']}
    formal = [{'episode': episode, 'condition': 'research'} for episode in validation if episode not in excluded][:3]
    if len(formal) != 3:
        raise ValueError('three distinct formal HCC cases are required')
    return {'data_sha256': _sha(data_path), 'split_sha256': _sha(split_path),
            'formal': formal, 'historical': cases, 'reference_hashes': reference_hashes}, reference_files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--isolation-receipt', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, help='authorized NAS data root for original cell lookup')
    args = parser.parse_args(argv)
    source, archive = args.source.resolve(), args.archive.resolve()
    out = args.out.absolute()
    if any(root == out.resolve() or root in out.resolve().parents for root in (source, archive)):
        raise ValueError('HCC batch output must be separate from input archives')
    lock, reference_files = lock_cohorts(source, archive)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    reference_dir = out / 'references'
    reference_dir.mkdir(mode=0o700)
    for name, path in reference_files.items():
        content = path.read_bytes()
        (reference_dir / name).write_bytes(content)
    for group in ('formal', 'historical'):
        for row in lock[group]:
            condition = row['condition']
            with_references = condition == 'paper_code'
            prepared = prepare_case(source, row['episode'], out / group / condition, image=args.image,
                                    isolation_receipt=args.isolation_receipt, condition=condition, grounding=True,
                                    source_root=args.source_root,
                                    references=reference_dir if with_references else None,
                                    reference_hashes=lock['reference_hashes'] if with_references else None)
            row['prepared'] = Path(prepared['case_directory']).relative_to(out).as_posix()
    write_json(out / 'cohort-lock.json', lock)
    print(f"Prepared {len(lock['formal'])} formal and {len(lock['historical'])} historical HCC tasks.")


if __name__ == '__main__':
    main()
