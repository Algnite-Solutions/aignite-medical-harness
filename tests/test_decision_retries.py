import json
from pathlib import Path

import pytest

from ama.runner import execute
from tests.support.fakes import FakeModel, call, calls
from tests.support.data import messages, rows
from tests.support.data import example, write_dataset


def single_turn(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    episode = example()
    episode['turns'] = episode['turns'][:1]
    write_dataset(root, [episode])
    (root / 'instructions.txt').write_text('Return a synthetic answer, following the Decision contract.')
    return root


def strict(answer='Synthetic', citations=None):
    return json.dumps({'answer': {'findings': answer},
                       'citations': citations or [], 'reasoning_summary': 'Based on supplied synthetic evidence.'})


def test_invalid_envelope_can_be_corrected_with_raw_attempt_preserved(tmp_path):
    bad = json.dumps({'findings': 'Synthetic', 'citations': [], 'reasoning_summary': 'Synthetic'})
    model = FakeModel(bad, strict())
    run = execute(single_turn(tmp_path), model, decision_retries=1, max_calls=2, runs_root=tmp_path / 'runs')
    row, = rows(run)
    assert row['termination'] == 'completed' and row['model_calls'] == 2
    assert [r['strict_compliance'] for r in row['decision_attempts']] == [False, True]
    assert any(m.get('content') == bad for m in messages(run))
    assert 'Correct the format' in str(model.requests[1][0][-1]['content'])
    assert json.loads((run / 'manifest.json').read_text())['decision_retries'] == 1
    assert len([e for e in rows(run, 'diagnostics.jsonl') if e['kind'] == 'decision_validation']) == 2


def test_no_retry_by_default_and_no_parser_relaxation(tmp_path):
    bad = '{"findings":"Synthetic","citations":[]}'
    model = FakeModel(bad)
    run = execute(single_turn(tmp_path), model, runs_root=tmp_path / 'runs')
    row, = rows(run)
    assert row['termination'] == 'invalid_decision' and row['decision'] is None
    assert len(model.requests) == 1 and 'decision_attempts' not in row


def test_correction_shares_budget_with_tool_round_trip(tmp_path):
    bad = '{"findings":"Synthetic","citations":[]}'
    model = FakeModel(calls(call()), bad)
    run = execute(single_turn(tmp_path), model, tools_path='examples/tools.py', decision_retries=2,
                  max_calls=2, runs_root=tmp_path / 'runs')
    row, = rows(run)
    assert row['termination'] == 'invalid_decision'
    assert row['model_calls'] == 2 and len(model.requests) == 2
    assert len(row['decision_attempts']) == 1


def test_failed_correction_stays_invalid_and_does_not_gain_a_decision(tmp_path):
    model = FakeModel('{"citations":[]}', '{"citations":[]}')
    run = execute(single_turn(tmp_path), model, decision_retries=1, max_calls=3, runs_root=tmp_path / 'runs')
    row, = rows(run)
    assert row['decision'] is None and row['termination'] == 'invalid_decision'
    assert all(not x['strict_compliance'] for x in row['decision_attempts'])


def test_valid_answer_and_api_failure_are_not_retried(tmp_path):
    from ama.model import ModelError
    for index, reply in enumerate([strict(), ModelError('offline')]):
        folder = tmp_path / str(index)
        folder.mkdir()
        model = FakeModel(reply)
        execute(single_turn(folder), model, decision_retries=2, runs_root=folder / 'runs')
        assert len(model.requests) == 1


@pytest.mark.parametrize('value', [-1, 3, True, 1.0])
def test_invalid_retry_count_rejected_before_model(tmp_path, value):
    with pytest.raises(ValueError, match='decision_retries'):
        execute(tmp_path, FakeModel(), decision_retries=value)


def test_tool_round_trip_can_then_correct_format_when_budget_allows(tmp_path):
    bad = '{"findings":"Synthetic","citations":[]}'
    model = FakeModel(calls(call()), bad, strict())
    run = execute(single_turn(tmp_path), model, tools_path='examples/tools.py', decision_retries=1,
                  max_calls=3, runs_root=tmp_path / 'runs')
    row, = rows(run)
    assert row['model_calls'] == 3 and row['termination'] == 'completed'
    assert [r['model_calls'] for r in row['decision_attempts']] == [2, 1]
    assert [r['strict_compliance'] for r in row['decision_attempts']] == [False, True]
    assert any(m.get('content') == bad for m in messages(run))


@pytest.mark.parametrize("options", [
    {"concurrency": 2}, {"max_run_seconds": 1},
    {"recovery": {}}, {"resume_runs": ["prior-run"]},
    {"research_config": "unused.json"},
])
def test_correction_rejects_unsupported_budget_combinations(tmp_path, options):
    model = FakeModel()
    with pytest.raises(ValueError):
        execute(tmp_path, model, decision_retries=1, **options)
    assert not model.requests


def test_legacy_correction_preserves_v2_contract(tmp_path):
    reply = json.loads(strict())
    reply["turn_id"] = "t1"
    model = FakeModel('{"citations":[]}', json.dumps(reply))
    run = execute(single_turn(tmp_path), model, decision_retries=1, max_calls=2,
                  output_contract_version=2, runs_root=tmp_path / "runs")
    row, = rows(run)
    assert row["termination"] == "completed"
    assert row["output_validation"]["strict_compliance"] is True
    assert '"turn_id": "t1"' in model.requests[1][0][-1]["content"]
