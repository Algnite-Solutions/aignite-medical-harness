"""Frozen, resumable single-trajectory evaluation of the current eight-expert UI."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil
import threading
import time
import unicodedata
import re
import urllib.error
import urllib.request
import uuid

from ama.model import Model, ModelError, GENERATION_OPTIONS, wire_messages
from ama.recorder import write_json
from ama.web import WebApp
from ama.web_medthink import MedThinkDataset, MEDTHINK_SYSTEM
from ama.image_analysis_tools import SII_IMAGE_TOOL
from ama.image_service import sii_service_url
from ama.diagnosis_extraction import recover_diagnosis, VERSION as PARSER_VERSION


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def tree(root):
    return {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts}


def token_f1(candidate, reference):
    def tokens(text):
        return Counter(re.findall('[a-z0-9]+', unicodedata.normalize('NFKC', text or '').lower()))
    a, b = tokens(candidate), tokens(reference)
    return 2 * sum((a & b).values()) / (sum(a.values()) + sum(b.values())) if a or b else 0.


class BatchDataset(MedThinkDataset):
    """Decode each Arrow row group once; share immutable originals across workers."""
    def __init__(self, path, count):
        super().__init__(path)
        self._load()
        self.rows = {}
        for group in range(self.reader.metadata.num_row_groups):
            remaining = count - len(self.rows)
            if remaining <= 0:
                break
            values = self.reader.read_row_group(group).slice(0, remaining).to_pylist()
            for value in values:
                self.rows[f'medthink-test-{len(self.rows)+1:06d}'] = value
        if len(self.rows) != count:
            raise ValueError('Dataset contains fewer cases than requested')

    def row(self, case_id):
        if case_id not in self.rows:
            raise ValueError('Case is outside the frozen test subset')
        return self.rows[case_id]


def prepare(root, project, count, endpoint, workers, image_service=None):
    root, project = Path(root).resolve(), Path(project).resolve()
    root.mkdir(parents=True, exist_ok=False)
    snapshot = root / 'snapshot'
    shutil.copytree(project / 'src/ama', snapshot / 'src/ama',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (snapshot / 'scripts').mkdir()
    for name in ['medthink_expert_pass1.py', 'medthink_llm_judge.py']:
        shutil.copy2(project / 'scripts' / name, snapshot / 'scripts' / name)
    source_path = Path(os.environ.get("AMA_MEDTHINK_TEST_PARQUET", project / "datasets/MedThinkVQA/test.parquet"))
    source = BatchDataset(source_path.expanduser().resolve(), count)
    if source.fingerprint() != '0b513ac32496a36fa2a4319c0d88632e48a8411870b64b9098fd7f0265ab23eb':
        raise ValueError('Unexpected MedThinkVQA test data fingerprint')
    cases = []
    for key in source.rows:
        case, reference = source.case(key), source.reference(key)
        if not reference['correct_answer_text'].strip():
            raise ValueError('Missing reference: ' + key)
        images = []
        for item in case['images']:
            raw, suffix, _ = source.image(key, item['index'])
            images.append({**item, 'sha256': hashlib.sha256(raw).hexdigest(), 'suffix': suffix})
        cases.append({'case_id': key, 'case': case, 'reference': reference, 'images': images})
    write_json(root / 'cases.json', cases)
    endpoints = [p.strip().rstrip('/') for p in endpoint.split(',')]
    config = read(project / 'ama.json')
    config["models"] = {"qwen35": dict(config["models"]["qwen35"], base_url=endpoints[0] + "/v1")}
    config.pop("web_pool", None)
    config.pop("server_model_pool", None)
    config["sii_image_service"] = {"base_url": image_service or sii_service_url(project / "ama.json")}
    write_json(root / 'ama.json', config)
    for i, origin in enumerate(endpoints):
        replica_config = json.loads(json.dumps(config))
        for model in replica_config['models'].values():
            model['base_url'] = origin + '/v1'
        write_json(root / f'ama-{i}.json', replica_config)
    manifest = {'created_at': now(), 'dataset': 'MedThinkVQA', 'split': 'test',
                'selection': 'First 500 cases in original Parquet row order' if count == 500 else 'Original row-order prefix',
                'source_path': str(source.path.resolve()), 'source_sha256': source.fingerprint(),
                'case_count': count, 'case_ids': list(source.rows), 'repeats': 1,
                'agent_config': {'model': 'qwen35', 'system': MEDTHINK_SYSTEM, 'thinking': True,
                                 'temperature': 1., 'max_calls': 32, 'tools': [SII_IMAGE_TOOL]},
                'input_config': {'agent_image_indices': [], 'include_findings': False, 'instruction': ''},
                'workers': workers, 'endpoint': endpoints[0], 'endpoints': endpoints,
                'gateway_routing': 'Least active cases, alternating ties; diagnosis and judge use the configured model endpoints; the single-image SII service is shared',
                'generation_protocol': 'One autonomous Agent trajectory per case; no search, rollout or answer selection. Network-only retries reuse the same request ID; generated answers are never redrawn.',
                'grading': {'primary': 'pass@1 = diagnosis-equivalent successful cases / fixed case count',
                            'correct_labels': ['equivalent', 'more_specific_supported'],
                            'secondary': 'NFKC lowercase alphanumeric multiset token F1',
                            'judge': 'Qwen3.5-9B, separate reference-guided call; same-model judge limitation',
                            'generation_failure_score': 0, 'judge_failure_or_needs_review_score': 0,
                            'failure_rates_reported_separately': True, 'parser': PARSER_VERSION},
                'occupancy_policy': 'Keep occupancy running concurrently as explicitly requested',
                'snapshot_sha256': tree(snapshot), 'cases_sha256': sha(root / 'cases.json'),
                'config_sha256': sha(root / 'ama.json'),
                'gateway_config_sha256': {f'ama-{i}.json': sha(root/f'ama-{i}.json') for i in range(len(endpoints))}}
    write_json(root / 'experiment.json', manifest)
    write_json(root / 'progress.json', {'status': 'prepared', 'completed': 0, 'expected': count})
    return manifest


class RecordedModel(Model):
    """Current wire protocol plus durable request IDs, transport retries and raw logs."""
    def __init__(self, name, config, timeout, folder):
        super().__init__(name, config, timeout)
        self.folder, self.sequence = folder, 0

    def complete(self, history, tools=None, *, tool_choice=None):
        self.sequence += 1
        folder = self.folder / f'main-request-{self.sequence:02d}'
        folder.mkdir()
        payload = {'model': self.config['model'], 'messages': wire_messages(history),
                   **{k: self.config[k] for k in GENERATION_OPTIONS if k in self.config}}
        if tools:
            payload['tools'] = tools
            if tool_choice is not None:
                payload['tool_choice'] = tool_choice
        endpoint = self.config['base_url'].rstrip('/') + '/chat/completions'
        key = uuid.uuid4().hex
        write_json(folder / 'request.json', {'endpoint': endpoint, 'request_id': key, 'payload': payload})
        if self.on_request:
            self.on_request({'endpoint': endpoint, 'payload': payload})
        for attempt in range(1, 4):
            request = urllib.request.Request(endpoint, data=json.dumps(payload).encode(),
                headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self._key,
                         'Idempotency-Key': key})
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=self.timeout) as response:
                    raw = json.load(response)
                write_json(folder / 'response.json', raw)
                choice = raw['choices'][0]
                if not isinstance(choice['message'], dict):
                    raise ValueError('Invalid assistant message')
                self.last_usage, self.last_finish_reason = raw.get('usage'), choice.get('finish_reason')
                return choice['message']
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                status = getattr(exc, 'code', None)
                retryable = status is None or status in {408, 429, 500, 502, 503, 504}
                write_json(folder / f'transport-{attempt}.json', {'time': now(), 'error': str(exc), 'http_status': status,
                           'retryable': retryable, 'request_id': key})
                if attempt == 3 or not retryable:
                    raise ModelError('model connection failed: ' + str(exc), http_status=status) from exc
                time.sleep(2 ** (attempt - 1))
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ModelError('model returned invalid response; no answer redraw: ' + str(exc)) from exc


def load_judge(root):
    spec = importlib.util.spec_from_file_location('frozen_diagnosis_judge', root / 'snapshot/scripts/medthink_llm_judge.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def judge_answer(folder, result, case, manifest, judge):
    output = folder / 'judgment.json'
    if output.exists():
        return read(output)
    if result['failure'] or not result['prediction']:
        value = {'status': 'generation_failure', 'score': 0, 'label': 'abstained', 'reason': result['failure']}
    else:
        context = {'imaging_findings': case['case']['imaging_findings'], 'discussion': case['reference']['discussion']}
        data = {'QUESTION': case['case']['question'], 'CLINICAL_HISTORY': case['case']['clinical_history'],
                'REFERENCE_DIAGNOSIS': result['reference'], 'REFERENCE_CONTEXT': context,
                'CANDIDATE_DIAGNOSIS': result['prediction']}
        payload = {**judge.GENERATION, 'messages': [{'role': 'system', 'content': judge.SYSTEM},
                    {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}]}
        key = uuid.uuid4().hex
        write_json(folder / 'judge_request.json', {'request_id': key, 'payload': payload})
        for attempt in range(1, 4):
            try:
                request = urllib.request.Request(manifest['endpoint'] + '/v1/chat/completions',
                    data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json', 'Idempotency-Key': key})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=600) as response:
                    raw = json.load(response)
                write_json(folder / 'judge_response.json', raw)
                choice = raw['choices'][0]
                if choice.get('finish_reason') in {'length', 'max_tokens'}:
                    raise ValueError('Judge truncated')
                value = {'status': 'judged', **judge.parse_judgment(choice['message'], '\n'.join(context.values())),
                         'usage': raw.get('usage'), 'finish_reason': choice.get('finish_reason')}
                break
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                status = getattr(exc, 'code', None)
                retry = status is None or status in {408, 429, 500, 502, 503, 504}
                write_json(folder / f'judge_transport-{attempt}.json', {'error': str(exc), 'http_status': status, 'request_id': key})
                if retry and attempt < 3:
                    time.sleep(2 ** (attempt - 1))
                    continue
                value = {'status': 'judge_failed', 'score': 0, 'label': None, 'error': str(exc)}
                break
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                value = {'status': 'judge_failed', 'score': 0, 'label': None, 'error': str(exc)}
                break
    write_json(output, value)
    return value


def run_case(root, case, dataset, manifest, judge):
    folder = root / 'cases' / case['case_id']
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / 'result.json'
    if output.exists():
        result = read(output)
        if sha(output) != (folder / 'result.sha256').read_text().strip():
            raise ValueError('Stored result checksum mismatch')
        return result
    genfile = folder / 'generation.json'
    if genfile.exists():
        result = read(genfile)
    else:
        started = now()
        records = folder / 'records'
        prior = list((records / 'medthink').glob('*/report.json'))
        if prior:
            # Resume a completed response from disk; never redraw interrupted trajectories.
            report = read(prior[0])
        else:
            app = WebApp(root / manifest.get('config_filename', 'ama.json'), records,
                         model_factory=lambda name, config, timeout: RecordedModel(name, config, timeout, folder))
            app.medthink.dataset = dataset
            payload = {'case_id': case['case_id'], **manifest['input_config'], 'config': manifest['agent_config']}
            write_json(folder / 'input.json', payload)
            report = app.medthink.start(payload)
            session = app.sessions[report['id']]
            session.completed.wait()
            deadline = time.monotonic() + 30
            while report['status'] == 'running':
                if time.monotonic() > deadline:
                    raise RuntimeError('Final report not persisted after Agent finished')
                time.sleep(.1)
                report = app.medthink.get(session.id)
        trace = Path(report['run_dir']) / 'trace.jsonl'
        events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        final = recover_diagnosis(report.get('answer'))
        failure = None if report['status'] == 'completed' else report['status']
        responses = [e for e in events if e['kind'] == 'model_response']
        if responses and responses[-1].get('finish_reason') in {'length', 'max_tokens'}:
            failure = 'final_response_truncated'
        if not final:
            failure = failure or 'missing_final_diagnosis'
        result = {'case_id': case['case_id'], 'case_number': case['case']['number'], 'repeat': 1,
                  'started_at': started, 'generated_at': now(), 'run_id': report['id'], 'run_dir': report['run_dir'],
                  'answer': report.get('answer'), 'prediction': final.answer if final else None,
                  'extraction': asdict(final) if final else None, 'reference': case['reference']['correct_answer_text'],
                  'failure': failure, 'error': report.get('error'), 'status': report['status'],
                  'f1': token_f1(final.answer, case['reference']['correct_answer_text']) if final and not failure else 0.,
                  'tool_call_count': report.get('tool_call_count', 0), 'images_read': report.get('images_read', []),
                  'unread_image_ids': report.get('unread_image_ids', []),
                  'tool_errors': sum(e.get('status') == 'error' for e in events if e['kind'] == 'tool_result'),
                  'tool_usage': dict(Counter(e['name'] for e in events if e['kind'] == 'tool_call')),
                  'main_responses': len(responses), 'main_truncations': sum(e.get('finish_reason') in {'length', 'max_tokens'} for e in responses)}
        # Preserve an integrity digest for all actual inputs and raw responses.
        write_json(folder / 'generation_checksums.json', tree(records))
        write_json(genfile, result)
    result = {**result, 'gateway': manifest['endpoint'],
              'judge': judge_answer(folder, result, case, manifest, judge), 'finished_at': now()}
    write_json(output, result)
    (folder / 'result.sha256').write_text(sha(output) + '\n')
    return result


def summarize(root, manifest, results, active, status):
    n = len(results)
    correct = sum(r['judge']['score'] for r in results)
    summary = {'updated_at': now(), 'status': status, 'completed': n, 'expected': manifest['case_count'],
               'active': active, 'correct': correct, 'pass_at_1_completed_subset': correct / n if n else None,
               'pass_at_1': correct / manifest['case_count'] if n == manifest['case_count'] else None,
               'mean_f1_completed_subset': sum(r['f1'] for r in results) / n if n else None,
               'failures': dict(Counter(r['failure'] for r in results if r.get('failure'))),
               'judge_status': dict(Counter(r['judge']['status'] for r in results)),
               'judge_labels': dict(Counter(r['judge'].get('label') for r in results)),
               'tool_usage': dict(sum((Counter(r.get('tool_usage', {})) for r in results), Counter())),
               'tool_errors': sum(r.get('tool_errors', 0) for r in results),
               'main_truncations': sum(r.get('main_truncations', 0) for r in results),
               'self_judge_limitation': 'Same Qwen3.5-9B judge; not independently expert-validated clinical accuracy'}
    write_json(root / 'summary.json', summary)
    write_json(root / 'progress.json', summary)
    write_json(root / 'results.json', sorted(results, key=lambda r: r['case_number']))
    return summary


def run(root):
    root = Path(root).resolve()
    lock = (root / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = read(root / 'experiment.json')
    if tree(root / 'snapshot') != manifest['snapshot_sha256'] or sha(root / 'cases.json') != manifest['cases_sha256'] or sha(root / 'ama.json') != manifest['config_sha256']:
        raise ValueError('Frozen source or configuration changed')
    if any(sha(root/name) != digest for name,digest in manifest['gateway_config_sha256'].items()):
        raise ValueError('Frozen gateway configuration changed')
    dataset = BatchDataset(manifest['source_path'], manifest['case_count'])
    if dataset.fingerprint() != manifest['source_sha256']:
        raise ValueError('Source dataset changed')
    judge = load_judge(root)
    os.environ.setdefault('AISTUDIO_API_KEY', 'local')
    os.environ['AMA_IMAGE_SERVICE_URL'] = manifest['endpoint']
    os.environ['AMA_VISION_CONFIG'] = str(root / 'ama.json')
    results, active, futures = [], {}, {}
    gateway_lock = threading.Lock()
    gateway_active = [0] * len(manifest['endpoints'])
    gateway_cursor = 0
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    cases = read(root / 'cases.json')
    write_json(root / 'process.json', {'pid': os.getpid(), 'started_at': now(), 'workers': manifest['workers']})
    print(json.dumps({'event': 'started', 'time': now(), 'workers': manifest['workers'], 'expected': len(cases)}), flush=True)
    def worker(case):
        nonlocal gateway_cursor
        assignment = root / 'cases' / case['case_id'] / 'gateway.json'
        with gateway_lock:
            if assignment.exists():
                index = read(assignment)['index']
            else:
                index = min(range(len(gateway_active)), key=lambda i:(gateway_active[i], (i-gateway_cursor)%len(gateway_active)))
                gateway_cursor = (index+1) % len(gateway_active)
                assignment.parent.mkdir(parents=True, exist_ok=True)
                write_json(assignment, {'index':index, 'endpoint':manifest['endpoints'][index]})
            gateway_active[index] += 1
        setting = {**manifest, 'endpoint':manifest['endpoints'][index], 'config_filename':f'ama-{index}.json'}
        try:
            return run_case(root, case, dataset, setting, judge)
        except Exception as exc:
            # Infrastructure/driver faults are visible and are not silently re-sampled.
            folder = root / 'cases' / case['case_id']
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / 'worker_error.json', {'error': repr(exc), 'time': now()})
            raise
        finally:
            with gateway_lock:
                gateway_active[index] -= 1
    with ThreadPoolExecutor(max_workers=manifest['workers']) as pool:
        pending = iter(cases)
        def dispatch():
            if stop.is_set():
                return False
            try:
                case = next(pending)
            except StopIteration:
                return False
            futures[pool.submit(worker, case)] = case
            active[case['case_id']] = now()
            return True
        for _ in range(manifest['workers']):
            if not dispatch():
                break
        summarize(root, manifest, results, active, 'running')
        try:
            while futures:
                from concurrent.futures import wait, FIRST_COMPLETED
                done, _ = wait(futures, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    case = futures.pop(future)
                    active.pop(case['case_id'], None)
                    results.append(future.result())
                    print(json.dumps({'event': 'case_completed', 'time': now(), 'case': case['case_id'],
                                      'completed': len(results), 'correct': results[-1]['judge']['score'],
                                      'f1': results[-1]['f1'], 'failure': results[-1]['failure']}), flush=True)
                    dispatch()
                summarize(root, manifest, results, active, 'draining' if stop.is_set() else 'running')
        except BaseException:
            stop.set()
            summarize(root, manifest, results, active, 'driver_failed')
            raise
    state = 'completed' if len(results) == manifest['case_count'] else 'stopped'
    print(json.dumps(summarize(root, manifest, results, active, state)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--count', type=int, default=500)
    parser.add_argument('--workers', type=int, default=32)
    parser.add_argument('--endpoint', default='http://127.0.0.1:8000', help='Comma-separated model origins')
    parser.add_argument('--image-service', help='SII service origin for this experiment')
    args = parser.parse_args()
    if args.action == 'prepare':
        print(json.dumps(prepare(args.out, args.project, args.count, args.endpoint, args.workers, args.image_service), ensure_ascii=False))
    else:
        run(args.out)
