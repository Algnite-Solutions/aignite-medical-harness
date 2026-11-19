import copy
import json
from pathlib import Path
import shutil

import pytest

from tests.support.fakes import FakeModel, call, calls
from tests.test_web_medthink import dataset  # noqa: F401
from scripts.medthink_batch import prepare, run_job, aggregate, token_f1, score, transient_error, GROUPS
from ama.model import wire_messages
from ama.tools import load_tools
from ama import medical_tools, retrieval_state


def test_diagnosis_f1_multiset_normalization_and_failure_denominator():
    assert token_f1('Aortic aneurysm', 'aortic aneurysm')['f1'] == 1
    assert token_f1('aorta aorta', 'aorta')['f1'] == pytest.approx(2 / 3)
    assert token_f1('Maroteaux–Lamy syndrome', 'maroteaux-lamy syndrome')['f1'] == 1
    assert token_f1('', 'disease')['f1'] == 0
    reference = {'correct_answer_text': 'Beta'}
    assert score({'status': 'completed', 'answer': 'Final diagnosis: Beta', 'reference': reference})['f1'] == 1
    assert score({'status': 'completed', 'answer': 'Probably Beta.', 'reference': reference})['failure'] == 'missing_final_diagnosis'
    assert score({'status': 'failed', 'answer': 'Final diagnosis: Beta', 'reference': reference})['f1'] == 0
    manifest = {'case_count': 2, 'repeats': 2, 'case_ids': ['a', 'b'], 'groups': GROUPS, 'expected_runs': 8, 'metric': {}}
    rows = [{'group': g, 'case_id': c, 'repeat': r, 'f1': float(r == 1), 'failure': None if r == 1 else 'failed'}
            for g in GROUPS for c in ('a', 'b') for r in (1, 2)]
    assert aggregate(manifest, rows)['groups']['full_tools']['avg_at_8_f1'] == .5
    assert aggregate(manifest, rows[:-1])['groups']['without_pubmed']['avg_at_8_f1'] is None


def test_ablation_uses_same_agent_and_images_and_resume_never_requeries(tmp_path, dataset, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    shutil.copytree(project / 'src/ama', tmp_path / 'src/ama')
    (tmp_path / 'scripts').mkdir()
    shutil.copy2(project / 'scripts/medthink_batch.py', tmp_path / 'scripts/medthink_batch.py')
    shutil.copy2(project / 'pyproject.toml', tmp_path / 'pyproject.toml')
    shutil.copy2(project / 'ama.json', tmp_path / 'ama.json')
    root = tmp_path / 'experiment'
    manifest = prepare(root, tmp_path, count=2, repeats=2)
    models = []
    def factory(name, config, timeout):
        if name == 'qwen35':
            model = FakeModel(calls(call('analyze_images', '{"query":"Inspect","image_ids":["image-1"]}', 'v')),
                {'role': 'assistant', 'content': 'Final diagnosis: Beta', 'reasoning_content': 'Evidence summary.'})
            models.append(model)
        else:
            model = FakeModel({'role': 'assistant', 'content': 'Blue field.', 'reasoning_content': 'Observed blue.'})
        model.name, model.config, model.timeout = name, copy.deepcopy(config), timeout
        return model
    results = [run_job(root, group, case, repeat, factory) for group in GROUPS for case in manifest['case_ids'] for repeat in (1, 2)]
    assert aggregate(manifest, results)['status'] == 'completed'
    assert len(models) == 8 and all(r['f1'] == 1 for r in results)
    for i, model in enumerate(models):
        history, defs = model.requests[0]
        assert {d['function']['name'] for d in defs} == set(GROUPS['full_tools' if i < 4 else 'without_pubmed'])
        assert model.config['chat_template_kwargs']['enable_thinking'] is True
        wire = json.dumps(wire_messages(history))
        assert 'image-6' in wire and 'image_url' not in wire and 'data:image/' not in wire
        assert all(secret not in wire for secret in ('ANSWER_LEAK', 'GOLD_DISCUSSION', 'FINDINGS_SECRET', 'Beta'))
    for group in GROUPS:
        for case in manifest['case_ids']:
            for repeat in (1, 2):
                run_job(root, group, case, repeat, lambda *args: pytest.fail('Repeated a frozen answer'))
    attempt = root / 'groups/full_tools' / manifest['case_ids'][0] / 'repeat-01/attempt-01'
    (attempt / 'input.json').write_text('{}')
    with pytest.raises(ValueError, match='Integrity check failed'):
        run_job(root, 'full_tools', manifest['case_ids'][0], 1, factory)


def test_retry_policy_does_not_resample_bad_answers():
    assert transient_error('ModelError: model connection failed: URLError')
    assert transient_error('model endpoint returned HTTP 503')
    assert not transient_error('CallLimitExceeded: 32')
    assert not transient_error('model endpoint returned HTTP 401')
    assert not transient_error('missing_final_diagnosis')


def test_separately_loaded_tools_share_ncbi_pacing_state():
    one, two = load_tools(Path(medical_tools.__file__)), load_tools(Path(medical_tools.__file__))
    # Every dynamically loaded tool module imports the same process-wide state.
    assert medical_tools.retrieval_state is retrieval_state
    assert one[0].handler.__globals__["retrieval_state"] is two[0].handler.__globals__["retrieval_state"] is retrieval_state
    assert len(one) == len(two) == 4


@pytest.mark.parametrize('which,args', [('paper_fulltext', {'pmcid': 'PMC123'}),
                                       ('clinical_trial_search', {'condition': 'asthma'})])
def test_other_retrieval_tools_retry_transient_failures_and_report_final_cause(monkeypatch, which, args):
    attempts = []
    def get(url):
        attempts.append(url)
        raise medical_tools.RetrievalError('Remote server returned HTTP 503', retryable=True)
    monkeypatch.setattr(medical_tools, '_get', get)
    monkeypatch.setattr(medical_tools.time, 'sleep', lambda _: None)
    result = getattr(medical_tools, which)(**args)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert result['retryable'] and 'HTTP 503' in result['detail']
