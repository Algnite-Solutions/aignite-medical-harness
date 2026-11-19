"""Frozen, one-sample, three-arm MCQ comparison on the existing development100.

Runs entirely on the two cloud hosts. Only outcome-free A--E options are added
to the clinical input; reference fields are used by the exact-letter scorer.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import threading

import medthink_expert_pass1 as base
import medthink_expert_controls as controls
from medthink_optimization_data import OptimizationAppMixin, OptimizationDataset, OptimizationLab
from ama.choice_extraction import recover_choice, VERSION
from ama.domain_expert_tools import EXPERT_TOOL_NAMES
from ama.web import WebApp
import ama.web_medthink as wm

ARMS = ('direct_vlm', 'agent_no_confidence', 'agent_with_confidence')
METADATA_SHA = '885310410be1a717af9ead74221b62d844c3552e53163c32c8b04c68870fa9d1'
ANSWER_CONTRACT = ('Answer the multiple-choice question in English. Explain the key evidence, '
    'differentials, and uncertainty briefly. Choose exactly one of the supplied options. '
    'End with a separate line: Final option: <A, B, C, D, or E>.')
ORIGINAL_MODEL = base.RecordedModel


def options_text(options):
    if not isinstance(options, dict) or set(options) != set('ABCDE'):
        raise ValueError('Expected the original five A--E options')
    if any(not isinstance(options[k], str) or not options[k].strip() for k in 'ABCDE'):
        raise ValueError('Empty option text')
    return 'Answer options:\n' + '\n'.join(f'{k}. {options[k]}' for k in 'ABCDE')


def case_prompt(case):
    text = f"Question:\n{case['question']}\n\nClinical history:\n{case['clinical_history']}"
    if case['is_longitudinal']:
        text += (f"\n\nLongitudinal case. Number of timepoints: {case['timepoint_count']}; "
                 f"interval: {case['interval_text']}")
    return text + '\n\n' + ANSWER_CONTRACT + '\n\nAdditional instructions:\n' + options_text(case['options'])


class LocalDevelopmentDataset(OptimizationDataset):
    """Original image bytes, SHA checked; validation partition is inaccessible."""
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        super().__init__(self.directory / 'cases.json', [], 'development')
        if base.sha(self.path) != METADATA_SHA:
            raise ValueError('Frozen case metadata changed')

    def row(self, case_id):
        if case_id not in self.source:
            raise ValueError('Case is outside the development partition')
        with self.case_locks[case_id]:
            with self.lock:
                if case_id in self.cache:
                    return self.cache[case_id]
            record = self.source[case_id]
            row = copy.deepcopy(record['row'])
            expected = {v['path']: v for v in record['images']}
            for slot in range(1, 50):
                name = row.get(f'image_{slot:02d}_path')
                if not name:
                    continue
                path = (self.directory / name).resolve()
                if not path.is_relative_to(self.directory):
                    raise ValueError('Invalid image path')
                raw = path.read_bytes()
                check = expected[name]
                if len(raw) != check['bytes'] or hashlib.sha256(raw).hexdigest() != check['sha256']:
                    raise ValueError('Original image integrity failure')
                row[f'image_{slot:02d}'] = {'bytes': raw, 'path': name}
            with self.lock:
                self.cache[case_id] = row
            return row

    def case(self, case_id):
        case = super().case(case_id)
        case['options'] = copy.deepcopy(self.row(case_id)['options'])
        options_text(case['options'])
        return case

    def reference(self, case_id):
        ref = super().reference(case_id)
        ref['diagnosis_text'] = ref['correct_answer_text']
        if ref['correct_answer'] not in 'ABCDE' or len(ref['correct_answer']) != 1:
            raise ValueError('Invalid reference letter')
        ref['correct_answer_text'] = ref['correct_answer']
        return ref


class MCQLab(OptimizationLab):
    def start(self, payload):
        payload = copy.deepcopy(payload)
        payload['instruction'] = options_text(self.dataset.case(payload['case_id'])['options'])
        return super().start(payload)


class MCQApp(OptimizationAppMixin, WebApp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.medthink = MCQLab(self)

    def create_session(self, payload):
        state = super().create_session(payload)
        session = self.sessions[state['id']]
        set_matched_descriptions(session, visible=True)
        return session.snapshot()


class MCQNoConfidenceApp(OptimizationAppMixin, controls.NoConfidenceApp):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.medthink = MCQLab(self)

    def create_session(self, payload):
        state = super().create_session(payload)
        session = self.sessions[state['id']]
        set_matched_descriptions(session, visible=False)
        return session.snapshot()


def set_matched_descriptions(session, *, visible):
    for name, tool in session.agent.tools.items():
        domain = name.removesuffix('_expert_with_confidence')
        tool.description = (f'Consult the {domain} visual expert. Pass exactly one released image ID '
            'and a focused question. The remote expert reads the original image and returns its answer '
            'and analysis. The original question, clinical history, answer options, and controlled '
            'image modality metadata are supplied automatically. Modality mismatch is advisory; '
            'this tool does not auto-route. Each call is independent. Identical requests reuse cached results.')
        if visible:
            tool.description += (' It also returns confidence: the estimated probability that its answer '
                'is correct (0–1, or null if unavailable). This estimate can be wrong and its calibration '
                'may not transfer to the current question.')
    session._save_manifest()
    session.recorder.history(session.agent, episode_id='session')


def app_factory(config, *args, **kwargs):
    cls = MCQNoConfidenceApp if Path(config).parent.name == 'agent_no_confidence' else MCQApp
    return cls(config, *args, **kwargs)


def model_factory(name, config, timeout, folder):
    cls = controls.NoConfidenceModel if folder.parent.parent.name == 'agent_no_confidence' else ORIGINAL_MODEL
    return cls(name, config, timeout, folder)


def exact_score(folder, result, case, manifest, judge=None):
    output = folder / 'judgment.json'
    value = {'status': 'scored_exact_option',
        'score': int(not result.get('failure') and result.get('prediction') == result['reference']),
        'prediction': result.get('prediction'), 'reference': result['reference'],
        'method': 'Explicit final option letter; no semantic judge or answer redraw',
        'parser': VERSION}
    if output.exists():
        if base.read(output) != value:
            raise ValueError('Existing score differs from frozen protocol')
    else:
        base.write_json(output, value)
    return value


def install_protocol():
    # Set once before threads start; never mutate the process-wide protocol per case.
    wm.ANSWER_INSTRUCTION = ANSWER_CONTRACT
    base.recover_diagnosis = recover_choice
    base.judge_answer = exact_score
    base.WebApp = app_factory
    base.RecordedModel = model_factory
    controls.case_prompt = case_prompt


def prepare(root, dataset, config_path, workflow, shard, workers):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    source = LocalDevelopmentDataset(dataset)
    ids = list(source.source)
    assert len(ids) == 100 and shard in (0, 1)
    selected = [key for i, key in enumerate(ids) if i % 2 == shard]
    items = []
    context = []
    from PIL import Image
    from io import BytesIO
    for key in selected:
        public = source.case(key)
        images = []
        visual = 0
        for img in public['images']:
            raw, suffix, _ = source.image(key, img['index'])
            images.append({**img, 'sha256': hashlib.sha256(raw).hexdigest(), 'suffix': suffix})
            with Image.open(BytesIO(raw)) as pic:
                visual += controls.approximate_visual_tokens(*pic.size)
        text = case_prompt(public)
        bound = visual + len((text + controls.DIRECT_SYSTEM).encode()) + 250 * len(images) + 512
        if bound + 32768 > 65536:
            raise ValueError('Direct VLM needs an exact context audit, not image dropping: ' + key)
        if len(text) > 16000:
            raise ValueError('Clinical context exceeds service limit')
        context.append({'case_id': key, 'image_count': len(images), 'conservative_input_bound': bound})
        items.append({'case_id': key, 'case': public, 'images': images, 'reference': source.reference(key)})
    base.write_json(root / 'cases.json', items)
    base.write_json(root / 'context_preflight.json', context)
    config = base.read(config_path)
    endpoint = 'http://127.0.0.1:8205'
    for v in config['models'].values():
        v['base_url'] = endpoint + '/v1'
    config['image_analysis_service']['base_url'] = endpoint
    config['server_model_pool'] = {'workflow': workflow, 'replicas': 4, 'routing': 'server health, least in-flight then round robin'}
    for arm in ARMS:
        (root / 'arms' / arm).mkdir(parents=True)
        base.write_json(root / 'arms' / arm / 'ama.json', config)
    snapshot = Path(__file__).resolve().parents[1]
    manifest = {'created_at': base.now(), 'experiment': root.name, 'task': 'multiple_choice',
        'source': 'Previously frozen official TRAIN development100; original A--E options, no outcome-based selection',
        'source_metadata_sha256': METADATA_SHA, 'dataset_directory': str(source.directory),
        'workflow': workflow, 'shard': shard, 'case_count': 50, 'global_case_count': 100,
        'case_ids': selected, 'all_development_case_ids': ids, 'validation_cases_used': 0,
        'arms': list(ARMS), 'expected': 150, 'global_expected': 300, 'repeats': 1,
        'workers': workers, 'endpoint': endpoint, 'config_filename': 'ama.json',
        'direct_system': controls.DIRECT_SYSTEM, 'answer_contract': ANSWER_CONTRACT,
        'agent_config': {'model': 'qwen35', 'system': wm.MEDTHINK_SYSTEM, 'thinking': True,
            'temperature': 1., 'max_calls': 32, 'tools': list(EXPERT_TOOL_NAMES)},
        'input_config': {'agent_image_indices': [], 'include_findings': False},
        'visual_profile': 'Single original image per call; original question/history/choices and safe modality/submodality supplied automatically, identically for both Agent arms',
        'confidence_ablation': 'Only BERT score fields/provenance and associated guidance removed; original scores kept in private trace metadata',
        'tool_description_revision': 'Generic matched descriptions in both arms; only visible-score promise differs. No case-specific rules',
        'scoring': {'primary': 'Final option accuracy, fixed denominator100 per arm',
            'parser': VERSION, 'missing_or_failed_or_truncated_score': 0, 'llm_judge': False,
            'legacy_f1_field': 'Compatibility only: F1 of single option letters equals exact option accuracy, not diagnosis token F1'},
        'occupancy_policy': 'KEEP RUNNING concurrently per latest explicit user instruction; reported GPU utilization includes filler',
        'generation': 'One new trajectory per arm/case; no search or best-of-N. Network-only retries reuse request IDs; no generated answer redraw',
        'snapshot_root': str(snapshot), 'snapshot_sha256': base.tree(snapshot),
        'cases_sha256': base.sha(root / 'cases.json'),
        'config_sha256': {str(p.relative_to(root)): base.sha(p) for p in (root / 'arms').glob('*/*.json')}}
    base.write_json(root / 'experiment.json', manifest)
    summarize(root, manifest, [], {}, 'prepared')
    return manifest


def summarize(root, manifest, rows, active, status):
    groups = {}
    for arm in ARMS:
        data = [r for r in rows if r['arm'] == arm]
        correct = sum(r['judge']['score'] for r in data)
        groups[arm] = {'completed': len(data), 'expected': manifest['case_count'], 'correct': correct,
            'completed_subset_accuracy': correct / len(data) if data else None,
            'accuracy': correct / manifest['case_count'] if len(data) == manifest['case_count'] else None,
            'failures': dict(Counter(r['failure'] for r in data if r.get('failure'))),
            'tool_errors': sum(r.get('tool_errors', 0) for r in data),
            'main_truncations': sum(r.get('main_truncations', 0) for r in data)}
    value = {'updated_at': base.now(), 'status': status, 'workflow': manifest['workflow'],
        'completed': len(rows), 'expected': manifest['expected'], 'groups': groups, 'active': active}
    base.write_json(root / 'results.json', sorted(rows, key=lambda r: (r['arm'], r['case_id'])))
    base.write_json(root / 'summary.json', value)
    base.write_json(root / 'progress.json', value)
    return value


def run(root, limit=None, workers_override=None):
    root = Path(root).resolve()
    lock = (root / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = base.read(root / 'experiment.json')
    assert os.environ['WORKFLOW_ID'] == manifest['workflow']
    assert base.tree(Path(manifest['snapshot_root'])) == manifest['snapshot_sha256']
    assert base.sha(root / 'cases.json') == manifest['cases_sha256']
    assert all(base.sha(root / name) == h for name, h in manifest['config_sha256'].items())
    dataset = LocalDevelopmentDataset(manifest['dataset_directory'])
    install_protocol()
    os.environ['AISTUDIO_API_KEY'] = 'local'
    os.environ['AMA_IMAGE_SERVICE_URL'] = manifest['endpoint']
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    items = base.read(root / 'cases.json')
    rows, jobs, active = [], [], {}
    for item in items:
        for arm in ARMS:
            f = root / 'arms' / arm / 'cases' / item['case_id'] / 'result.json'
            if f.exists():
                assert base.sha(f) == f.with_name('result.sha256').read_text().strip()
                rows.append({**base.read(f), 'arm': arm})
            else:
                jobs.append((arm, item))
    if limit is not None:
        jobs = jobs[:limit]
    workers = workers_override or manifest['workers']
    base.write_json(root / 'process.json', {'pid': os.getpid(), 'workers': workers, 'started_at': base.now(), 'limit': limit})
    def work(arm, item):
        out = root / 'arms' / arm
        if arm == 'direct_vlm':
            result = controls.direct_case(out, item, dataset, manifest, None)
        else:
            result = base.run_case(out, item, dataset, manifest, None)
        return {**result, 'arm': arm}
    print(json.dumps({'event': 'started', 'time': base.now(), 'remaining': len(jobs), 'workers': workers}), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = iter(jobs)
        futures = {}
        def dispatch():
            if stop.is_set():
                return
            try:
                arm, item = next(pending)
            except StopIteration:
                return
            key = arm + '/' + item['case_id']
            active[key] = base.now()
            futures[pool.submit(work, arm, item)] = key
        for _ in range(workers):
            dispatch()
        summarize(root, manifest, rows, active, 'running')
        failed = False
        while futures:
            done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                key = futures.pop(future)
                active.pop(key)
                try:
                    result = future.result()
                except Exception as exc:
                    # Preserve partial requests. Stop dispatching rather than silently redraw.
                    (root / 'driver_errors').mkdir(exist_ok=True)
                    base.write_json(root / 'driver_errors' / (key.replace('/', '_') + '.json'),
                        {'job': key, 'error': repr(exc), 'time': base.now()})
                    failed = True
                    stop.set()
                else:
                    rows.append(result)
                    print(json.dumps({'event': 'completed', 'arm': result['arm'], 'case_id': result['case_id'],
                        'score': result['judge']['score'], 'failure': result.get('failure'), 'completed': len(rows), 'time': base.now()}), flush=True)
                dispatch()
            summarize(root, manifest, rows, active, 'draining' if stop.is_set() else 'running')
    status = 'completed' if len(rows) == manifest['expected'] else ('driver_failed' if failed else 'preflight_complete' if limit else 'stopped')
    summarize(root, manifest, rows, {}, status)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'run'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--dataset', type=Path)
    p.add_argument('--config', type=Path)
    p.add_argument('--workflow')
    p.add_argument('--shard', type=int)
    p.add_argument('--workers', type=int, default=24)
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.action == 'prepare':
        print(json.dumps(prepare(a.root, a.dataset, a.config, a.workflow, a.shard, a.workers)))
    else:
        run(a.root, a.limit)
