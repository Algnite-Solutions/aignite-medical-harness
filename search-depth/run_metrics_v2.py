#!/usr/bin/env python3
"""Plan or execute isolated answer-metric/depth experiments on existing frozen cases.

Default invocation only prints a plan. --execute starts real model/tool requests.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
import unicodedata
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'src'))

from ama.model import Model, ModelError, GENERATION_OPTIONS
from ama.image_catalog import format_image_catalog
from ama.confidence_guidance import with_tool_confidence
from block_search_v2 import RequestBudgetExceeded, SearchConfig, final_diagnosis, search
from metrics_v2 import ANSWER_PARSER_VERSION, METRICS
from oracle_metric_v2 import EmbeddingCache, OracleScorer
from semantic_metric_v2 import SemanticScorer

SYSTEM = with_tool_confidence(
    'You are a medical analysis agent. Answer in English by default. Use the provided '
    'information and available tools to answer the question. Original images are not '
    'provided; use their IDs with an appropriate tool to obtain textual observations. '
    'Distinguish observations from hypotheses, cite only evidence actually obtained, '
    'and state uncertainty. Never invent findings, sources, or tool results.')
QUESTION = 'What is the most likely diagnosis based on the clinical history and available images?'
FINAL_INSTRUCTION = ('Use tools as needed. When finished, end with a separate plain-text line: '
                     'Final diagnosis: <short diagnosis or insufficient evidence>.')
from ama.domain_expert_tools import EXPERT_TOOL_NAMES
AVAILABLE_TOOLS = EXPERT_TOOL_NAMES
DEFAULT_INPUT = REPO / 'runs/experiments/medthink50_avg8_20261023_152853'
TOOL_CONTEXT = ContextVar('search_v2_tool_context', default=None)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


class Trace:
    def __init__(self, root):
        self.root, self.lock, self.sequence = Path(root), threading.Lock(), 0
        self.request_sequence = 0
        self.root.mkdir(parents=True, exist_ok=True)

    def emit(self, kind, **fields):
        with self.lock:
            self.sequence += 1
            with (self.root / 'trace.jsonl').open('a') as stream:
                stream.write(json.dumps({'sequence': self.sequence, 'time': now(),
                                         'kind': kind, **fields}, ensure_ascii=False) + '\n')
                stream.flush()

    def next_request(self):
        with self.lock:
            self.request_sequence += 1
            return self.request_sequence


class ReplicaSlots:
    def __init__(self, endpoints, limit):
        self.endpoints, self.gate = list(endpoints), threading.BoundedSemaphore(limit)
        self.lock, self.active, self.total, self.counter = threading.Lock(), [0]*len(endpoints), [0]*len(endpoints), 0

    @contextmanager
    def reserve(self):
        with self.gate:
            with self.lock:
                index = min(range(len(self.active)), key=lambda i: (self.active[i], (i-self.counter) % len(self.active)))
                self.counter += 1
                self.active[index] += 1
                self.total[index] += 1
            try:
                yield index
            finally:
                with self.lock:
                    self.active[index] -= 1

    def snapshot(self):
        with self.lock:
            return {url: {'active': self.active[i], 'requests': self.total[i]} for i, url in enumerate(self.endpoints)}


class Provider:
    """Cached generation settings, bounded concurrency, transport-only retries and trace."""
    def __init__(self, model_name, config, endpoints, trace, *, max_inflight=8,
                 max_calls=20000, timeout=600, retries=2, pool=None):
        self.name, self.config = model_name, copy.deepcopy(config)
        self.endpoints, self.trace = list(endpoints), trace
        if not self.endpoints or min(max_inflight, max_calls, timeout) <= 0 or retries < 0:
            raise ValueError('Positive provider limits and at least one endpoint are required')
        self.pool = pool or ReplicaSlots(endpoints, max_inflight)
        self.max_calls, self.timeout, self.retries = max_calls, timeout, retries
        self.lock, self.calls, self.usage = threading.Lock(), 0, Counter()

    def complete(self, history, tools=None, *, label, role='agent', overrides=None):
        for attempt in range(self.retries + 1):
            with self.pool.reserve() as index:
                with self.lock:
                    if self.calls >= self.max_calls:
                        raise RequestBudgetExceeded(f'Model request limit reached: {self.max_calls}')
                    self.calls += 1
                    call = self.trace.next_request()
                cfg = dict(self.config, base_url=self.endpoints[index])
                if overrides:
                    cfg.update({key: overrides[key] for key in GENERATION_OPTIONS if key in overrides})
                folder = self.trace.root / 'provider' / f'call-{call:06d}'
                folder.mkdir(parents=True)
                started = time.monotonic()
                model = None
                try:
                    model = Model(self.name, cfg, self.timeout)
                    def capture(request):
                        with gzip.open(folder / 'request.json.gz', 'wt') as stream:
                            json.dump(request, stream, ensure_ascii=False)
                        self.trace.emit('model_request', label=label, role=role, call=call,
                                        attempt=attempt + 1, endpoint=request['endpoint'],
                                        request_path=str((folder / 'request.json.gz').relative_to(self.trace.root)))
                    model.on_request = capture
                    message = model.complete(copy.deepcopy(history), tools=copy.deepcopy(tools))
                    if hasattr(self.pool, 'succeeded'):
                        self.pool.succeeded(index)
                    response = {'message': message, 'usage': model.last_usage,
                                'finish_reason': model.last_finish_reason}
                    save(folder / 'response.json', response)
                    with self.lock:
                        if isinstance(model.last_usage, dict):
                            for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
                                self.usage[key] += model.last_usage.get(key, 0) or 0
                    self.trace.emit('model_response', label=label, role=role, call=call,
                                    attempt=attempt + 1, message=message, usage=model.last_usage,
                                    finish_reason=model.last_finish_reason,
                                    reasoning_status='provided' if message.get('reasoning_content') else 'not_returned',
                                    duration_ms=int((time.monotonic() - started) * 1000))
                    if model.last_finish_reason in ('length', 'max_tokens'):
                        raise ValueError('Generation truncated; response preserved, not resampled')
                    return response
                except Exception as exc:
                    transient = isinstance(exc, ModelError) and (
                        exc.http_status in (408, 429, 500, 502, 503, 504) or
                        'model connection failed:' in str(exc))
                    if transient and hasattr(self.pool, 'failed'):
                        self.pool.failed(index, exc)
                    save(folder / 'error.json', {'error': f'{type(exc).__name__}: {exc}',
                                                'retryable': transient, 'attempt': attempt + 1})
                    self.trace.emit('model_error', label=label, role=role, call=call,
                                    error=f'{type(exc).__name__}: {exc}', retryable=transient,
                                    attempt=attempt + 1)
                    if not transient or attempt == self.retries:
                        raise
            time.sleep(2 ** attempt)


class VisionModel:
    def __init__(self, provider):
        self.provider, self.name = provider, provider.name
        self.config = dict(provider.config)
        self.last_usage = self.last_finish_reason = None

    def complete(self, history, tools=None):
        response = self.provider.complete(history, tools, label=TOOL_CONTEXT.get() or 'vision',
                                          role='vision', overrides=self.config)
        self.last_usage, self.last_finish_reason = response['usage'], response['finish_reason']
        return response['message']


class Environment:
    def __init__(self, provider, image_paths, tool_names, history, *, label='initial',
                 terminal=False, answer=None, terminal_context=None, oracle_scorer=None, semantic_scorer=None):
        from ama.tools import load_tools
        self.provider, self.image_paths, self.tool_names = provider, dict(image_paths), tuple(tool_names)
        self.history, self.label = copy.deepcopy(history), label
        self.terminal, self.answer = terminal, answer
        self.terminal_context = copy.deepcopy(terminal_context)
        self.oracle_scorer = oracle_scorer
        self.semantic_scorer = semantic_scorer
        tools = [tool for tool in load_tools(REPO / 'src/ama/medical_tools.py') if tool.name in tool_names]
        self.tools = {tool.name: tool for tool in tools}
        for tool in tools:
            if tool.on_images:
                tool.on_images(dict(image_paths))
        self.definitions = [tool.definition() for tool in tools]

    def emit(self, kind, **fields):
        self.provider.trace.emit(kind, **fields)

    def fork(self, label):
        # Fresh per-branch image analyzer/cache/counters; histories are deep copies.
        return Environment(self.provider, self.image_paths, self.tool_names, self.history,
                           label=label, terminal=self.terminal, answer=self.answer,
                           terminal_context=self.terminal_context, oracle_scorer=self.oracle_scorer,
                           semantic_scorer=self.semantic_scorer)

    def score_oracle(self, samples, label):
        if self.oracle_scorer is None:
            raise ValueError('Missing evaluator-only Oracle scorer')
        return self.oracle_scorer.score(samples, label)

    def score_semantic(self, samples, label, similarity_floor):
        if self.semantic_scorer is None:
            raise ValueError('Missing evaluator-only semantic scorer')
        result = self.semantic_scorer.evaluate(samples, label, similarity_floor,
                                               anchor_answer=self.answer if self.terminal else None)
        result['probe_context'] = 'before_terminal_answer' if self.terminal else 'current_history'
        return result

    def propose(self, label):
        if self.terminal:
            raise ValueError('Cannot propose actions after a terminal answer')
        return self.provider.complete(self.history, self.definitions or None, label=label)['message']

    def apply(self, message, label):
        if self.terminal:
            raise ValueError('Terminal state is absorbing')
        message = copy.deepcopy(message)
        if message.get('role', 'assistant') != 'assistant':
            raise ValueError('Expected assistant action')
        message.setdefault('role', 'assistant')
        calls = message.get('tool_calls') or []
        if not calls:
            diagnosis = final_diagnosis(message.get('content'))
            if not diagnosis:
                raise ValueError('Final action has no unambiguous Final diagnosis field')
            self.terminal_context = copy.deepcopy(self.history)
            self.history.append(message)
            self.terminal, self.answer = True, diagnosis
            return
        if not isinstance(calls, list):
            raise ValueError('tool_calls must be a list')
        ids = [call.get('id') if isinstance(call, dict) else None for call in calls]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError('Unique nonempty tool call IDs are required')
        self.history.append(message)
        from ama import retrieval_state
        for call in calls:
            function = call.get('function') or {}
            self.emit('tool_call', label=label, tool_call_id=call['id'], **function)
            token = TOOL_CONTEXT.set(label + '/tool-' + call['id'])
            network_token = retrieval_state.event_path.set(self.provider.trace.root / 'retrieval_events.jsonl')
            metadata, status = {}, 'returned'
            try:
                if call.get('type') != 'function' or function.get('name') not in self.tools:
                    raise ValueError(f'Unknown or invalid tool: {function.get("name")}')
                result = self.tools[function['name']].invoke(function.get('arguments', '{}'))
                if result.images:
                    raise ValueError('This experiment accepts textual tool observations only')
                text, metadata = result.text or 'done', result.metadata
                status = 'error' if metadata.get('status') == 'error' else 'returned'
                try:
                    structured = json.loads(text)
                except (ValueError, TypeError):
                    structured = None
                if isinstance(structured, dict) and (structured.get('error') or structured.get('status') == 'error'):
                    status = 'error'
                if result.evidence_ids:
                    text += '\nCiteable evidence IDs: ' + json.dumps(result.evidence_ids)
            except RequestBudgetExceeded:
                raise
            except Exception as exc:
                text, status = json.dumps({'error': f'{type(exc).__name__}: {exc}'}), 'error'
            finally:
                TOOL_CONTEXT.reset(token)
                retrieval_state.event_path.reset(network_token)
            self.history.append({'role': 'tool', 'tool_call_id': call['id'], 'content': text})
            self.emit('tool_result', label=label, tool_call_id=call['id'], name=function.get('name'),
                      content=text, metadata=metadata, status=status)

    def probe(self, prompt, label):
        # Do not feed a proposed terminal diagnosis back as evidence for its self-assessment.
        context = self.terminal_context if self.terminal else self.history
        response = self.provider.complete(context + [{'role': 'user', 'content': prompt}],
                                          tools=None, label=label, role='metric_probe')
        return response['message']


def build_history(case, image_paths):
    prompt = f'Question:\n{QUESTION}\n\nClinical history:\n{case["clinical_history"]}'
    if case.get('is_longitudinal'):
        prompt += (f'\n\nLongitudinal case. Number of timepoints: {case.get("timepoint_count")}; '
                   f'interval: {case.get("interval_text", "")}')
    prompt += '\n\n' + FINAL_INSTRUCTION
    metadata = {f'image-{i+1}':item for i,item in enumerate(case.get('images',[]))}
    prompt += '\n\n' + format_image_catalog(image_paths, metadata or None)
    prompt += '. Original pixels are not included; obtain textual observations through available tools.'
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]


def plan_jobs(case_ids, metrics, depths, repeats):
    jobs = []
    for repeat in range(1, repeats + 1):
        for case in case_ids:
            if 0 in depths:
                jobs.append({'case_id': case, 'repeat': repeat, 'metric': 'baseline', 'depth': 0})
            jobs.extend({'case_id': case, 'repeat': repeat, 'metric': metric, 'depth': depth}
                        for metric in metrics for depth in depths if depth > 0)
    return jobs


def token_f1(prediction, reference):
    def tokens(text):
        return re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', text or '').lower())
    a, b = Counter(tokens(prediction)), Counter(tokens(reference))
    overlap = sum((a & b).values())
    return 2 * overlap / (sum(a.values()) + sum(b.values())) if a and b else 0.


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-experiment', type=Path, default=DEFAULT_INPUT,
                    help='Existing frozen MedThink experiment containing inputs/cases.json')
    ap.add_argument('--config', type=Path, default=REPO / 'ama.json')
    ap.add_argument('--model', default='qwen35')
    ap.add_argument('--base-urls', nargs='+', default=[f'http://127.0.0.1:{p}/v1' for p in range(8000, 8004)])
    ap.add_argument('--metrics', nargs='+', choices=METRICS, default=list(METRICS[:3]))
    ap.add_argument('--depths', nargs='+', type=int, choices=range(4), default=[0, 1, 2, 3])
    ap.add_argument('--limit', type=int, default=50)
    ap.add_argument('--cases', nargs='+')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--candidates', type=int, default=8)
    ap.add_argument('--rollouts', type=int, default=1,
                    help='Continuations per root for depth>1; depth=1 always evaluates each root once')
    ap.add_argument('--eval-samples', type=int, default=8)
    ap.add_argument('--semantic-similarity-floor', type=float, default=.8,
                    help='Soft semantic match is max(0, (cosine-floor)/(1-floor)); experimental, not a synonym guarantee')
    ap.add_argument('--max-steps', type=int, default=32)
    ap.add_argument('--max-inflight', type=int, default=8)
    ap.add_argument('--workers', type=int, default=1, help='Concurrent case/metric/depth jobs; share one global request pool')
    ap.add_argument('--baseline-group', choices=('full_tools', 'without_pubmed'),
                    help='Reuse exact captured baseline input messages/tool definitions for each case')
    ap.add_argument('--embed-url', default='http://127.0.0.1:8100/v1/embeddings')
    ap.add_argument('--max-api-calls', type=int, default=20000, help='Per job, including probes, vision and retries')
    ap.add_argument('--branch-workers', type=int, default=4)
    ap.add_argument('--eval-workers', type=int, default=8)
    ap.add_argument('--timeout', type=float, default=600)
    ap.add_argument('--tools', nargs='+', choices=AVAILABLE_TOOLS, default=list(AVAILABLE_TOOLS))
    ap.add_argument('--tool-proxy', default=os.environ.get('AISTUDIO_TOOL_PROXY', 'http://127.0.0.1:13678'))
    ap.add_argument('--output', type=Path)
    ap.add_argument('--execute', action='store_true', help='Actually run models/tools; otherwise print plan only')
    ap.add_argument('--resume', action='store_true', help='Continue the exact plan in --output; never resample saved results')
    return ap


def load_plan(args):
    if args.resume and args.output is None:
        raise ValueError('--resume requires --output pointing to an existing experiment')
    for name in ('limit', 'repeats', 'max_inflight', 'max_api_calls', 'workers'):
        if getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if args.timeout <= 0 or not args.base_urls:
        raise ValueError('Positive timeout and at least one endpoint required')
    if any(len(values) != len(set(values)) for values in (args.metrics, args.depths, args.tools, args.base_urls)):
        raise ValueError('Duplicate metrics, depths, tools or endpoints are not allowed')
    rows = read(args.input_experiment / 'inputs/cases.json')
    by_id = {row['id']: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError('Frozen inputs contain duplicate case IDs')
    if args.cases is None and args.limit > len(rows):
        raise ValueError(f'Requested {args.limit} cases but frozen inputs contain only {len(rows)}')
    case_ids = args.cases or [row['id'] for row in rows[:args.limit]]
    if not case_ids or len(set(case_ids)) != len(case_ids) or set(case_ids) - set(by_id):
        raise ValueError('Select distinct cases present in the frozen inputs')
    if any(not isinstance(by_id[case]['reference'].get('correct_answer_text'), str) or
           not by_id[case]['reference']['correct_answer_text'].strip() for case in case_ids):
        raise ValueError('Each case requires an evaluator-only reference diagnosis for F1 reporting')
    config = read(args.config)['models'][args.model]
    baseline_requests = {}
    if args.baseline_group:
        for case in case_ids:
            captured = sorted((args.input_experiment / 'groups' / args.baseline_group / case).glob('repeat-*/attempt-*/records/*/initial_request.json'))
            if not captured:
                raise ValueError(f'Missing captured baseline input: {case}')
            path = captured[0]
            payload = read(path)['payload']
            if [tool['function']['name'] for tool in payload['tools']] != list(args.tools):
                raise ValueError('Selected tools must exactly match the baseline request tool order')
            if any(payload.get(key) != config.get(key) for key in GENERATION_OPTIONS
                   if key in payload or key in config) or payload['model'] != config['model']:
                raise ValueError('Generation settings differ from the captured baseline')
            baseline_requests[case] = {'path': str(path.resolve()), 'sha256': digest(path)}
    settings = {metric: asdict(SearchConfig(metric=metric, depth=1, candidates=args.candidates,
                   rollouts=args.rollouts, eval_samples=args.eval_samples, max_steps=args.max_steps,
                   branch_workers=args.branch_workers, eval_workers=args.eval_workers,
                   semantic_similarity_floor=args.semantic_similarity_floor)) for metric in args.metrics}
    jobs = plan_jobs(case_ids, args.metrics, args.depths, args.repeats)
    plan = {'version': 2, 'input_experiment': str(args.input_experiment.resolve()),
            'input_manifest_sha256': digest(args.input_experiment / 'inputs/cases.json'),
            'case_ids': case_ids, 'repeats': args.repeats, 'metrics': args.metrics, 'depths': args.depths,
            'settings': settings, 'model': args.model, 'generation_config': config,
            'base_urls': args.base_urls, 'tools': args.tools, 'max_inflight': args.max_inflight,
            'workers': args.workers, 'baseline_group': args.baseline_group,
            'baseline_requests': baseline_requests, 'embed_url': args.embed_url,
            'max_api_calls': args.max_api_calls, 'timeout': args.timeout, 'tool_proxy': args.tool_proxy,
            'system_prompt': SYSTEM, 'question': QUESTION, 'final_instruction': FINAL_INSTRUCTION,
            'shared_depth0_baseline': True, 'expected_jobs': len(jobs), 'jobs': jobs,
            'image_delivery': 'tool_only', 'selection': 'maximum endpoint metric; signed gain diagnostic only',
            'terminal_probe_context': 'evidence context before proposed final answer; proposal excluded',
            'normalization': 'NFKC/casefold/[a-z0-9]+; no semantic merging; invalid probes retain denominator'}
    return plan, by_id


def image_paths(input_root, row):
    root = input_root.resolve()
    paths = {}
    for i, item in enumerate(sorted(row['case']['images'], key=lambda x: x['index']), 1):
        record = row['images'][str(item['index'])]
        path = (root / record['path']).resolve()
        if root not in path.parents or digest(path) != record['sha256']:
            raise ValueError(f'Frozen image integrity check failed: {path}')
        paths[f'image-{i}'] = path
    return paths


def job_folder(root, job):
    return root / 'jobs' / job['metric'] / f'depth-{job["depth"]}' / job['case_id'] / f'repeat-{job["repeat"]:02d}'


def saved_job(root, job):
    folder = job_folder(root, job)
    result_path = folder / 'result.json'
    if result_path.exists():
        if digest(result_path) != (folder / 'result.sha256').read_text().strip():
            raise ValueError(f'Saved result checksum mismatch: {result_path}')
        return read(result_path)
    # Recover a completed atomic attempt result if interrupted before publishing its pointer.
    for attempt_result in sorted(folder.glob('attempt-*/result.json'), reverse=True):
        checksum = attempt_result.with_name('result.sha256')
        if not checksum.exists() or digest(attempt_result) != checksum.read_text().strip():
            raise ValueError(f'Completed attempt requires integrity review: {attempt_result}')
        result = read(attempt_result)
        if any(result.get(key) != value for key, value in job.items()):
            raise ValueError(f'Completed attempt identity mismatch: {attempt_result}')
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'result.sha256').write_text(digest(attempt_result) + '\n')
        save(result_path, result)
        return result
    return None


def run_job(root, job, plan, row, pool=None, embeddings=None):
    existing = saved_job(root, job)
    if existing is not None:
        return existing
    folder = job_folder(root, job)
    result_path = folder / 'result.json'
    attempts = len(list(folder.glob('attempt-*')))
    attempt = folder / f'attempt-{attempts + 1:02d}'
    trace = Trace(attempt)
    provider = Provider(plan['model'], plan['generation_config'], plan['base_urls'], trace,
                        max_inflight=plan['max_inflight'], max_calls=plan['max_api_calls'], timeout=plan['timeout'], pool=pool)
    metric = plan['metrics'][0] if job['depth'] == 0 else job['metric']
    config = SearchConfig(**{**plan['settings'][metric], 'depth': job['depth']})
    try:
        paths = image_paths(Path(plan['input_experiment']), row)
        history = build_history(row['case'], paths)
        captured = plan.get('baseline_requests', {}).get(job['case_id'])
        payload = None
        if captured:
            if digest(captured['path']) != captured['sha256']:
                raise ValueError('Captured baseline input changed')
            payload = read(captured['path'])['payload']
            history = copy.deepcopy(payload['messages'])
        scorer = OracleScorer(row['reference']['correct_answer_text'],
            embeddings or EmbeddingCache(plan.get('embed_url', 'http://127.0.0.1:8100/v1/embeddings')), trace) if metric == 'oracle_similarity' else None
        semantic = SemanticScorer(EmbeddingCache(plan.get('embed_url', 'http://127.0.0.1:8100/v1/embeddings'),
                                  event_prefix='semantic'), trace) if metric == 'semantic_concentration' else None
        env = Environment(provider, paths, plan['tools'], history, oracle_scorer=scorer, semantic_scorer=semantic)
        if payload and env.definitions != payload['tools']:
            raise ValueError('Runtime tool definitions differ from the captured baseline')
        save(attempt / 'initial_input.json', {'history': history, 'tools': env.definitions,
             'config': asdict(config), 'images': {key: {'path': str(path), 'sha256': digest(path)} for key, path in paths.items()}})
        save(attempt / 'reference.json', row['reference'])  # evaluator-only; never passed to search
        outcome = search(env, config)
    except Exception as exc:
        outcome = {'stop': 'error', 'prediction': None, 'history': [], 'steps': 0,
                   'error': f'{type(exc).__name__}: {exc}'}
        trace.emit('job_error', **outcome)
    except BaseException as exc:
        save(attempt / 'interrupted.json', {'error': type(exc).__name__, 'time': now()})
        raise
    reference = row['reference']['correct_answer_text']
    result = {**job, **outcome, 'metric': job['metric'], 'reference': reference,
              'f1': token_f1(outcome.get('prediction'), reference) if outcome['stop'] == 'final_answer' else 0.,
              'model_requests': provider.calls, 'usage': dict(provider.usage), 'finished_at': now(),
              'attempt_path': str(attempt.relative_to(root))}
    save(attempt / 'result.json', result)
    (attempt / 'result.sha256').write_text(digest(attempt / 'result.json') + '\n')
    (folder / 'result.sha256').write_text(digest(attempt / 'result.json') + '\n')
    save(result_path, result)
    checksums = {str(path.relative_to(attempt)): digest(path) for path in attempt.rglob('*')
                 if path.is_file() and path.name != 'checksums.json'}
    save(attempt / 'checksums.json', checksums)
    return result


def summarize(plan, results):
    groups = []
    for metric in plan['metrics']:
        for depth in plan['depths']:
            rows = [r for r in results if r['depth'] == depth and
                    r['metric'] == ('baseline' if depth == 0 else metric)]
            expected = len(plan['case_ids']) * plan['repeats']
            groups.append({'metric': metric, 'depth': depth, 'completed': len(rows), 'expected': expected,
                           'mean_f1': sum(r['f1'] for r in rows) / expected if len(rows) == expected else None,
                           'mean_f1_completed': sum(r['f1'] for r in rows) / len(rows) if rows else None,
                           'failure_count': sum(r['stop'] != 'final_answer' for r in rows),
                           'shared_baseline': depth == 0})
    return {'updated_at': now(), 'completed': len(results), 'expected': plan['expected_jobs'],
            'status': 'completed' if len(results) == plan['expected_jobs'] else 'incomplete',
            'groups': groups, 'metric': 'diagnosis token F1; failures zero; full fixed denominator'}


def configure_proxy(value):
    keys = ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy', 'ALL_PROXY', 'all_proxy')
    for key in keys:
        os.environ.pop(key, None)
    if value != 'direct':
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy'):
            os.environ[key] = value
    bypass = ','.join(filter(None, [os.environ.get('NO_PROXY'), os.environ.get('no_proxy'),
                                   'localhost', '127.0.0.1']))
    os.environ['NO_PROXY'] = os.environ['no_proxy'] = bypass


def main(argv=None):
    args = parser().parse_args(argv)
    plan, rows = load_plan(args)
    if not args.execute:
        print(json.dumps({'mode': 'plan_only', 'case_count': len(plan['case_ids']),
              **{key: plan[key] for key in ('metrics', 'depths', 'repeats', 'expected_jobs', 'settings',
                                            'shared_depth0_baseline', 'base_urls', 'image_delivery', 'workers', 'max_inflight', 'baseline_group')}}, indent=2))
        return 0
    for line in (REPO / '.env').read_text().splitlines() if (REPO / '.env').exists() else []:
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('\"\''))
    configure_proxy(args.tool_proxy)
    # Validate credentials/config without sending an inference request.
    Model(args.model, plan['generation_config'], args.timeout)
    root = args.output or REPO / 'runs/experiments' / (datetime.now().strftime('search_metrics_v2_%Y%m%dT%H%M%S-') + uuid.uuid4().hex[:8])
    sources = {str(p.relative_to(REPO)): digest(p) for p in [HERE / 'metrics_v2.py', HERE / 'block_search_v2.py', HERE / 'oracle_metric_v2.py', HERE / 'semantic_metric_v2.py', Path(__file__),
               *sorted((REPO / 'src/ama').glob('*.py'))]}
    if args.resume:
        saved = read(root / 'manifest.json')
        if saved['plan'] != plan or saved['source_sha256'] != sources:
            raise ValueError('Resume requires identical plan, inputs, generation settings and source code')
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / 'manifest.json', {'created_at': now(), 'plan': plan, 'source_sha256': sources})
        for relative in sources:
            destination = root / 'snapshot' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((REPO / relative).read_bytes())
    print(f'Experiment: {root}', flush=True)
    pool = ReplicaSlots(plan['base_urls'], plan['max_inflight'])
    embeddings = EmbeddingCache(plan['embed_url'])
    stopped = threading.Event()
    def stop(signum, frame):
        stopped.set()
        print('Stopping new dispatch; waiting for in-flight jobs to finish.', flush=True)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (root / 'runner.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        results = [result for job in plan['jobs'] if (result := saved_job(root, job)) is not None]
        completed = {(r['metric'], r['depth'], r['case_id'], r['repeat']) for r in results}
        pending = [job for job in plan['jobs'] if (job['metric'], job['depth'], job['case_id'], job['repeat']) not in completed]
        configurations = list(dict.fromkeys((job['metric'], job['depth']) for job in plan['jobs']))
        pending.sort(key=lambda job: (job['repeat'],
            (configurations.index((job['metric'], job['depth'])) - plan['case_ids'].index(job['case_id'])) % len(configurations),
            plan['case_ids'].index(job['case_id'])))
        futures, offset = {}, 0
        try:
            with ThreadPoolExecutor(max_workers=plan['workers']) as executor:
                while futures or (offset < len(pending) and not stopped.is_set()):
                    while len(futures) < plan['workers'] and offset < len(pending) and not stopped.is_set():
                        job = pending[offset]
                        futures[executor.submit(run_job, root, job, plan, rows[job['case_id']], pool, embeddings)] = job
                        offset += 1
                    if not futures:
                        break
                    done, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
                    save(root / 'progress.json', {'updated_at': now(), 'completed': len(results), 'expected':len(plan['jobs']),
                        'active': list(futures.values()), 'replicas': pool.snapshot(), 'stopping': stopped.is_set()})
                    for future in done:
                        job = futures.pop(future)
                        result = future.result()
                        results.append(result)
                        save(root / 'results.json', results)
                        save(root / 'summary.json', summarize(plan, results))
                        print(json.dumps({**job, 'stop': result['stop'], 'f1': result['f1'],
                                          'completed': len(results), 'expected': len(plan['jobs'])}), flush=True)
        finally:
            save(root / 'results.json', results)
            save(root / 'summary.json', summarize(plan, results))
    return 0 if len(results) == len(plan['jobs']) else 2


if __name__ == '__main__':
    raise SystemExit(main())
