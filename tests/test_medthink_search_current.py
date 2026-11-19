"""Current batch uses the exact Web state builder, search and request provider."""
import importlib.util
import json
from pathlib import Path


def module():
    path=Path(__file__).resolve().parents[1]/'scripts/medthink_search_current.py'
    spec=importlib.util.spec_from_file_location('medthink_current_test',path)
    value=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_current_protocol_is_two_tools_three_metrics_and_450_jobs():
    m=module()
    args=m.R.parser().parse_args(['--metrics',*m.METRICS,'--depths','1','2','3',
            '--tools','pubmed_search','analyze_images','--candidates','8','--eval-samples','8'])
    plan,rows=m.R.load_plan(args)
    assert plan['expected_jobs']==450
    assert plan['tools']==['pubmed_search','analyze_images']
    assert plan['metrics']==['semantic_concentration','evidence_sufficiency','oracle_similarity']
    assert all(s['candidates']==s['eval_samples']==8 and s['rollouts']==1 for s in plan['settings'].values())
    row=rows[plan['case_ids'][0]]
    paths=m.R.image_paths(m.R.DEFAULT_INPUT,row)
    history=m.R.build_history(row['case'],paths)
    assert history[0]['content']==m.R.SYSTEM
    assert row['reference']['correct_answer_text'] not in history[1]['content']
    assert 'image_url' not in json.dumps(history)
