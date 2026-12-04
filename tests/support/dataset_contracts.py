"""Synthetic source adapters for the mandatory importer lifecycle tests."""
import csv
import io
import json
import zipfile
from pathlib import Path

from ama.catalog import REGISTRY, SAMPLE_LOCKS
from ama.data import load_dataset
from ama.regression.inputs import digest
from ama.regression.snapshots import identity


def write(path, value):
    path.write_text(json.dumps(value))


def generic_lock(root, name, source, ids=None):
    ds = load_dataset(source)
    lock = root / 'cohort.json'
    write(lock, {'schema': 'ama-regression-cohort-v1', 'benchmark': name, 'suite': 'sample',
                 'version': REGISTRY[name].sample_version or 'synthetic-v1',
                 'scorer': REGISTRY[name].scorer, 'episode_ids': ids or [ep.id for ep in ds.episodes]})
    return lock


def rocov2(root, monkeypatch):
    from tests.support.rocov2 import source_fixture
    from ama.importers.rocov2 import import_rocov2
    source = root / 'imported'
    import_rocov2(source_fixture(root), source)
    return source, generic_lock(root, 'rocov2', source), {}


def symptom2disease(root, monkeypatch):
    from tests.support.symptom2disease import source_csv
    from ama.importers.symptom2disease import import_symptom2disease
    source = root / 'imported'
    import_symptom2disease(source_csv(root / 'source.csv'), source)
    return source, generic_lock(root, 'symptom2disease', source), {}


def mimic_cdm(root, monkeypatch):
    from tests.support.mimic_cdm import _source, _csv
    from ama.importers.mimic_cdm import import_mimic_cdm, TABLES, PATHOLOGIES
    from ama.importers.mimic_cdm_benchmark import build_benchmark
    raw = _source(root / 'raw')
    # Scale the established synthetic CSV source to four groups of 25.
    for name, columns in TABLES.items():
        with (raw / f'{name}.csv').open() as stream:
            row = next(csv.DictReader(stream))
        _csv(raw / f'{name}.csv', columns, [{**row, 'hadm_id': str(i)} for i in range(1, 101)])
    write(raw / 'pathology_ids.json', {label: list(range(i * 25 + 1, i * 25 + 26))
                                     for i, label in enumerate(PATHOLOGIES)})
    converted = root / 'converted'
    import_mimic_cdm(raw, converted)
    cohort = root / 'open-cohort'
    build_benchmark(converted / 'mimic_cdm_full_info', converted / 'mimic_cdm_interactive', cohort)
    lock = cohort / 'benchmark.json'
    return cohort / 'mimic_cdm_open_interactive', lock, {'trusted_source_sha256': digest(lock)}


def mimic_cxr(root, monkeypatch):
    from PIL import Image
    from tests.support.mimic_cxr import csv_gz
    from ama.importers.mimic_cxr_raw import prepare_raw
    from ama.importers.mimic_cxr import import_mimic_cxr
    raw_source = root / 'raw-source'; raw_source.mkdir()
    rows = []
    for i in range(100):
        sid = str(i + 100)
        row = {'subject_id': '10000001', 'study_id': sid, 'dicom_id': 'image' + sid}
        rows.append(row)
        path = raw_source / f'files/p10/p10000001/s{sid}/image{sid}.jpg'
        path.parent.mkdir(parents=True)
        Image.new('RGB', (4, 4), 'white').save(path)
    csv_gz(raw_source / 'mimic-cxr-2.0.0-split.csv.gz', [*rows[0], 'split'],
           [{**row, 'split': 'test'} for row in rows])
    csv_gz(raw_source / 'mimic-cxr-2.0.0-metadata.csv.gz', [*rows[0], 'ViewPosition'],
           [{**row, 'ViewPosition': 'AP'} for row in rows])
    with zipfile.ZipFile(raw_source / 'mimic-cxr-reports.zip', 'w') as archive:
        for row in rows:
            archive.writestr(f"files/p10/p10000001/s{row['study_id']}.txt",
                'FINDINGS: The lungs are clear. No pleural effusion or pneumothorax is present.\nIMPRESSION: Normal.')
    raw = root / 'raw'
    prepare_raw(raw_source, raw, split='test', limit=100)
    source = root / 'imported'
    import_mimic_cxr(raw, source, split='test', report_mode='findings-only')
    files = [{'path': str(path.relative_to(source)), 'sha256': digest(path), 'bytes': path.stat().st_size}
             for path in sorted(source.rglob('*')) if path.is_file()]
    manifest = root / 'transfer.json'; write(manifest, {'files': files})
    lock = root / 'cohort.json'
    write(lock, {'transfer_manifest_sha256': digest(manifest), 'file_count': len(files),
                 'episodes': 100, 'images': 100, 'split': 'test',
                 'scorer': REGISTRY['mimic-cxr'].scorer, 'snapshot': 'findings100-v1'})
    monkeypatch.setitem(SAMPLE_LOCKS, 'mimic-cxr', digest(lock))
    return source, lock, {'manifest': manifest}


def pathvqa(root, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from ama.importers.pathvqa import import_pathvqa, REPOSITORY, REVISION
    raw = root / 'raw'; (raw / 'data').mkdir(parents=True)
    buffer = io.BytesIO(); Image.new('RGB', (4, 4), 'red').save(buffer, format='JPEG')
    rows = [{'image': {'bytes': buffer.getvalue(), 'path': None}, 'question': f'Synthetic question {i}?',
             'answer': 'yes' if i < 49 else 'bright red'} for i in range(500)]
    files = []
    for split in ('train', 'validation', 'test'):
        path = raw / 'data' / f'{split}-00000-of-00001.parquet'
        pq.write_table(pa.Table.from_pylist(rows), path)
        files.append({'path': str(path.relative_to(raw)), 'sha256': digest(path), 'size': path.stat().st_size})
    write(raw / 'snapshot_manifest.json', {'repository': REPOSITORY, 'resolved_revision': REVISION, 'files': files})
    write(raw / 'source.lock.json', {'repository': REPOSITORY, 'revision': REVISION, 'files': files})
    source = root / 'imported'
    import_pathvqa(raw, source, source_lock=raw / 'source.lock.json')
    ds = load_dataset(source)
    ids = ds.info.splits['test'][:100]
    lock = root / 'cohort.json'
    write(lock, {'schema': 'ama-pathvqa-cohort-v2', 'episode_ids': ids,
        'question_types': {'binary': 49, 'open': 51}, 'public_identity': identity(source, ids),
        'evaluation_identity': identity(source, ids, include_targets=True)['evaluation_identity']})
    monkeypatch.setitem(SAMPLE_LOCKS, 'pathvqa', digest(lock))
    return source, lock, {}


def slake(root, monkeypatch):
    from PIL import Image
    from ama.importers.slake import REPOSITORY, REVISION, import_slake
    raw = root / 'raw'; raw.mkdir()
    buffer = io.BytesIO(); Image.new('RGB', (4, 4), 'red').save(buffer, format='PNG')
    with zipfile.ZipFile(raw / 'imgs.zip', 'w') as archive:
        archive.writestr('imgs/example.jpg', buffer.getvalue())
    for index, split in enumerate(('train', 'validation', 'test')):
        write(raw / f'{split}.json', [{'qid': index * 1000 + i, 'q_lang': 'en',
            'question': f'Synthetic question {i}?', 'img_name': 'example.jpg',
            'answer': 'yes', 'answer_type': 'CLOSED'} for i in range(100)])
    files = [{'path': name, 'size': (raw / name).stat().st_size, 'sha256': digest(raw / name)}
             for name in ('imgs.zip', 'train.json', 'validation.json', 'test.json')]
    source_lock = root / 'source.lock.json'
    write(source_lock, {'repository': REPOSITORY, 'revision': REVISION, 'files': files})
    source = root / 'imported'
    import_slake(raw, source, source_lock=source_lock)
    return source, generic_lock(root, 'slake', source, load_dataset(source).info.splits['test']), {}


def medagentbench(root, monkeypatch):
    from tests.support.medagentbench import write_snapshot
    from ama.importers.medagentbench import import_medagentbench, SMOKE_IDS, _EVAL_TIME
    source_repo = root / 'raw'
    tasks = source_repo / 'data/medagentbench'; tasks.mkdir(parents=True)
    graders = source_repo / 'src/server/tasks/medagentbench'; graders.mkdir(parents=True)
    write(tasks / 'test_data_v2.json', [{'id': f'task{i}_{j}', 'instruction': 'Synthetic task.',
        'context': _EVAL_TIME, 'eval_MRN': 'M1', **({'sol': ['M1']} if i == 1 else {})}
        for i in range(1, 11) for j in range(1, 31)])
    write(tasks / 'funcs_v1.json', [])
    for name in ('refsol.py', 'utils.py'):
        (graders / name).write_text('raise RuntimeError("must never execute references")')
    resources = {'Patient': [{'resourceType': 'Patient', 'id': 'P1',
        'identifier': [{'value': 'M1'}], 'birthDate': '1980-02-29'},
        {'resourceType': 'Patient', 'id': 'P2', 'identifier': [{'value': 'M2'}]}],
        'Observation': [{'resourceType': 'Observation', 'id': code, 'subject': {'reference': 'Patient/P1'},
            'code': {'coding': [{'code': code}]}, 'effectiveDateTime': time,
            'valueQuantity': {'value': value, 'unit': 'fixture-unit'}}
            for code, value, time in [('MG', 1.2, _EVAL_TIME), ('K', 3.3, _EVAL_TIME),
                                      ('GLU', 4.25, _EVAL_TIME), ('A1C', 7.0, '2023-11-01T00:00:00+00:00')]]}
    source = root / 'imported'
    import_medagentbench(source_repo, source, snapshot=write_snapshot(root / 'snapshot', resources))
    return source, generic_lock(root, 'medagentbench', source, list(SMOKE_IDS)), {}


def vqa_rad(root, monkeypatch):
    from tests.support.vqa_rad import source_fixture
    from ama.importers.vqa_rad import import_vqa_rad
    source = root / 'imported'
    import_vqa_rad(source_fixture(root / 'source'), source)
    ids = load_dataset(source).info.splits['test']
    return source, generic_lock(root, 'vqa-rad', source, ids), {}


def pmc_vqa(root, monkeypatch):
    from ama.importers.pmc_vqa import import_pmc_vqa
    from tests.support.pmc_vqa import source_fixture
    raw, source_lock = source_fixture(root)
    source = root / 'imported'
    import_pmc_vqa(raw, source, source_lock=source_lock)
    return source, generic_lock(root, 'pmc-vqa', source), {}


BUILDERS = {'pmc-vqa': pmc_vqa, 'vqa-rad': vqa_rad, 'mimic-cdm': mimic_cdm, 'mimic-cxr': mimic_cxr, 'pathvqa': pathvqa, 'slake': slake,
            'rocov2': rocov2, 'symptom2disease': symptom2disease, 'medagentbench': medagentbench}


def medframeqa(root, monkeypatch):
    """Synthetic colored frames, never real medical cases."""
    from PIL import Image
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ama.importers.medframeqa import import_medframeqa, REPOSITORY
    raw = root / 'raw'; raw.mkdir()
    frames = []
    for color in ('red', 'blue'):
        buffer = io.BytesIO(); Image.new('RGB', (4, 4), color).save(buffer, format='PNG')
        frames.append({'bytes': buffer.getvalue(), 'path': 'SECRET-answer-A.png'})
    rows = [{'question_id': f'synthetic-{i}', 'question': 'Compare frame 1 and frame 2.',
             'options': ['Red then blue', 'Blue then red'], 'correct_answer': 'A',
             'reasoning_chain': 'PRIVATE-EXPLANATION', 'image_1': frames[0], 'image_2': frames[1]}
            for i in range(100)]
    path = raw / 'test.parquet'; pq.write_table(pa.Table.from_pylist(rows), path)
    write(raw / 'snapshot_manifest.json', {'repository': REPOSITORY, 'resolved_revision': 'a' * 40,
        'files': [{'path': path.name, 'sha256': digest(path)}]})
    source = root / 'imported'; import_medframeqa(raw, source)
    from ama.importers.medframeqa import freeze_cohort
    lock = root / 'cohort.json'
    freeze_cohort(source, lock, suite='sample')
    return source, lock, {}


BUILDERS['medframeqa'] = medframeqa


def medxpertqa_mm(root, monkeypatch, *, test_count=100):
    from PIL import Image
    from ama.importers.medxpertqa_mm import import_medxpertqa_mm, REPOSITORY, REVISION, cohort_identity
    raw = root / 'raw'; (raw / 'MM').mkdir(parents=True)
    buffer = io.BytesIO(); Image.new('RGB', (4, 4), 'red').save(buffer, format='JPEG')
    with zipfile.ZipFile(raw / 'images.zip', 'w') as archive:
        for name in ('one.jpeg', 'two.jpeg'):
            archive.writestr('images/' + name, buffer.getvalue())
    for split, eid in [('dev', 'MM-dev'), ('test', 'MM-test')]:
        (raw / 'MM' / (split + '.jsonl')).write_text(''.join(json.dumps({'id': eid + str(i), 'question': 'Synthetic question?',
            'options': {'A': 'one', 'B': 'two'}, 'label': 'B', 'images': ['two.jpeg', 'one.jpeg']}) + '\n'
            for i in range(test_count if split == 'test' else 1)))
    lock = raw / 'source.lock.json'
    write(lock, {'repository': REPOSITORY, 'revision': REVISION, 'files': [
        {'path': n, 'sha256': digest(raw / n)} for n in ('MM/dev.jsonl', 'MM/test.jsonl', 'images.zip')]})
    source = root / 'imported'
    import_medxpertqa_mm(raw, source, source_lock=lock)
    cohort = generic_lock(root, 'medxpertqa-mm', source, load_dataset(source).info.splits['test'])
    data = json.loads(cohort.read_text()); data['source_identity'] = cohort_identity(source); write(cohort, data)
    return source, cohort, {}

BUILDERS['medxpertqa-mm'] = medxpertqa_mm


def agentclinic(root, monkeypatch):
    from ama.importers.agentclinic import import_agentclinic

    raw = root / "agentclinic.jsonl"
    with raw.open("w", encoding="utf-8") as stream:
        for index in range(1, 16):
            row = {"OSCE_Examination": {"Objective_for_Doctor": f"Synthetic presentation {index}",
                   "Patient_Actor": {"History": f"Private history {index}"},
                   "Physical_Examination_Findings": {"Vitals": f"Vital findings {index}"},
                   "Test_Results": {"Test A": f"Test findings {index}"},
                   "Correct_Diagnosis": f"Scoring-only diagnosis {index}"}}
            stream.write(json.dumps(row) + "\n")
    source = root / "imported"
    import_agentclinic(raw, source)
    return source, source / "cohort-lock.json", {}


BUILDERS['agentclinic-medqa'] = agentclinic


def agentclinic_variant(name):
    def build(root, monkeypatch):
        from ama.importers.agentclinic_variants import LANGUAGES, import_variant

        source = root / 'raw.jsonl'
        rows = []
        images = root / 'images'
        if name == 'agentclinic-nejm':
            from PIL import Image

            images.mkdir()
            for index in range(10):
                media = f'IC{index:04d}'
                Image.new('RGB', (2, 2), (index, 0, 0)).save(images / f'{index + 1:03d}_{media}.jpg')
                rows.append({'image_url': f'https://example.invalid/?id={media}',
                             'question': f'Unreleased full vignette {index}',
                             'patient_info': f'Private patient history {index}', 'physical_exams': f'Exam evidence {index}',
                             'answers': [{'text': f'Scoring-only diagnosis {index}', 'correct': True},
                                         {'text': 'Unreleased distractor', 'correct': False}]})
        else:
            locales = [(pair, language) for pair in range(3) for language in LANGUAGES] if name.endswith('-lang') else [(i, None) for i in range(10)]
            for index, (pair, language) in enumerate(locales):
                row = {'OSCE_Examination': {'Objective_for_Doctor': f'Synthetic presentation {index}',
                       'Patient_Actor': {'History': f'Private history {index}'},
                       'Physical_Examination_Findings': {} if name.endswith('-mimiciv') else {'Vitals': f'Exam evidence {index}'},
                       'Test_Results': {'Test A': f'Test findings {index}'},
                       'Correct_Diagnosis': f'Scoring-only diagnosis {index}'}}
                if name.endswith('-spec'):
                    row.update(specialty='Internal Medicine', id=f'spec-{index}')
                if language:
                    row.update(id=f'lang-{pair}-{language}', language=language, pair_id=f'pair-{pair}')
                rows.append(row)
        source.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        imported = root / 'imported'
        import_variant(name, source, imported)
        return imported, imported / 'cohort-lock.json', {}
    return build


for name in ('agentclinic-mimiciv', 'agentclinic-spec', 'agentclinic-lang', 'agentclinic-nejm'):
    BUILDERS[name] = agentclinic_variant(name)
