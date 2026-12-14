"""Shared synthetic helpers extracted without changing their behavior."""
import builtins
from copy import deepcopy
import io
import json
from pathlib import Path
import socket
import subprocess
import pytest
from ama.cli import main
from ama.regression.cli import check, default_site, list_benchmarks
from ama.regression.config import REGISTRY, Site
from ama.regression.inputs import canonical, digest, read_json
from ama.regression.prepare import prepare_bundle

def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')

def make_source(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'artifacts').mkdir()
    (source / 'artifacts/image.png').write_bytes(b'fixture image bytes')
    ids = ['private-case-A', 'private-case-B']
    episodes = [{'id': eid, 'turns': [{'id': 't1', 'observation': 'PRIVATE observation',
        'evidence': [{'id': 'image', 'file': 'artifacts/image.png'}]}]} for eid in ids]
    write_json(source / 'dataset.json', {'schema': 'ama-dataset', 'name': 'fixture', 'splits': {'test': ids}})
    (source / 'episodes.jsonl').write_text(''.join(json.dumps(ep) + '\n' for ep in episodes))
    (source / 'instructions.txt').write_text('Describe the image.')
    (source / 'targets.jsonl').write_text(''.join(json.dumps({'id': eid, 'turns': {
        't1': {'answer': {'caption': 'PRIVATE target'}}}}) + '\n' for eid in ids))
    write_json(source / 'eval.json', {'scorer': 'rocov2', 'rules': {'secret': 'PRIVATE scoring'}})
    source_lock = tmp_path / 'source-lock.json'
    write_json(source_lock, {'schema': 'ama-regression-cohort-v1', 'benchmark': 'rocov2',
                            'suite': 'sample', 'version': 'fixture-v1', 'scorer': 'rocov2', 'episode_ids': ids})
    return source, source_lock

def configured_scope(out):
    scope = read_json(out / 'scope.json')
    scope['model'] = {'alias': 'fixture', 'base_url': 'https://no-network.invalid/v1',
                      'model': 'fixture', 'api_key_env': 'NO_KEY_READ', 'vision': True, 'tools': False}
    scope['budget'] = {'max_calls_per_turn': 1, 'request_timeout_seconds': 30.0, 'evidence': 'unmeasured'}
    return scope

@pytest.fixture
def bundle(tmp_path):
    source, source_lock = make_source(tmp_path)
    out = tmp_path / 'bundle'
    result = prepare_bundle(source=source, out=out, benchmark='rocov2', suite='sample', source_lock=source_lock)
    assert result['episodes'] == 2 and result['acceptance'] == 'not_run'
    scope = configured_scope(out)
    config = {'schema': 'ama-regression-site-v1', 'benchmarks': {'rocov2': {'enabled': True, 'sample': scope}}}
    return source, out, config

def cdm_source(tmp_path):
    from ama.importers.mimic_cdm import ANSWER_MODES, PAIRED_PROTOCOL, PATHOLOGIES, QUESTION, task_instructions
    source = tmp_path / 'open_qa'
    source.mkdir()
    ids = [f'synthetic-{i:03}' for i in range(100)]
    write_json(source/'dataset.json', {'schema': 'ama-dataset', 'name': source.name,
                                      'splits': {'all': ids, 'sample': ids}})
    (source/'instructions.txt').write_text(task_instructions('open_qa'))
    binding = digest(source/'instructions.txt')
    episodes = [{'id': eid, 'turns': [{'id': 't1', 'observation': QUESTION, 'evidence': [{'id': 'hpi', 'text': 'synthetic HPI'}]}]} for eid in ids]
    (source/'episodes.jsonl').write_text(''.join(json.dumps(ep)+'\n' for ep in episodes))
    (source/'targets.jsonl').write_text(''.join(json.dumps({'id': eid, 'turns': {'t1': {
        'answer': 'Acute ' + PATHOLOGIES[i // 25], 'evaluator': 'open_qa', 'instructions_sha256': binding,
        'source_reference': 'Acute ' + PATHOLOGIES[i // 25],
        'coarse': {'answer': PATHOLOGIES[i // 25], 'labels': list(PATHOLOGIES)}}}})+'\n' for i,eid in enumerate(ids)))
    (source/'cases.jsonl').write_text(''.join(json.dumps({'hadm_id': eid, 'hpi': 'synthetic HPI', 'labs': []})+'\n' for eid in ids))
    write_json(source/'eval.json', {'answer': {'enabled': True, 'judge_model': 'dgx-qwen36', 'judge_prompt': 'rubric'}})
    write_json(source/'tool_data_files.json', ['cases.jsonl', 'lab_mapping.json'])
    write_json(source/'lab_mapping.json', [])
    lock = tmp_path/'benchmark.json'
    write_json(lock, {'protocol': PAIRED_PROTOCOL, 'sampling': 'balanced_random', 'seed': 42,
                     'sample': {'seed': 42, 'per_class': 25, 'episode_ids': ids},
                     'per_class': 25, 'excluded_admissions': 0, 'variants': list(ANSWER_MODES), 'episode_ids': ids})
    return source,lock


def preflight_execution(directory, *, capabilities=None, budgets=None):
    """Synthetic shared inference connection; preflight never loads a release or key."""
    model = directory / 'preflight-model.json'
    write_json(model, {'models': {'fixture': {'base_url': 'https://no-network.invalid/v1',
        'model': 'qwen-fixture', 'api_key_env': 'NO_KEY_READ'},
        'dgx-qwen36': {'base_url': 'http://10.214.105.106:8000/v1', 'model': 'qwen3.6', 'auth': 'none'}}})
    execution = directory / 'preflight-execution.json'
    write_json(execution, {'schema': 'ama-regression-execution-v1', 'model': 'fixture',
        'model_config_file': str(model), 'thinking_adapter': 'qwen_chat_template',
        'model_capabilities': capabilities,
        'release_manifest': '/not-read/release.json', 'release_sha256': 'a' * 64,
        'platform': 'linux/arm64', 'source_directory': '/not-read/src', 'budgets': budgets or {}})
    return execution
