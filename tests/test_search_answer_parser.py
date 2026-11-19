"""Response-format recovery without models, gold answers, or semantic guessing."""
import json

import pytest

from tests.test_search_metrics_v2 import modules  # noqa: F401


@pytest.mark.parametrize('body,method', [
    ('{"answer":"Mucopolysaccharidosis"}', 'json'),
    ('\ufeff{"answer":"Mucopolysaccharidosis"}', 'json'),
    ('```json\n{"answer":"Mucopolysaccharidosis"}\n```', 'fenced_json'),
    ('~~~JSON\n{"answer":"Mucopolysaccharidosis"}\n~~~', 'fenced_json'),
    ('{"answer":"Mucopolysaccharidosis"}\nFinal diagnosis: Mucopolysaccharidosis', 'json+final_field'),
    ('```json\n{"answer":"Mucopolysaccharidosis"}\n```\n\n**Final diagnosis:** Mucopolysaccharidosis.', 'fenced_json+final_field'),
    ('## Final diagnosis: Mucopolysaccharidosis', 'final_field'),
    ('**Answer:**\nMucopolysaccharidosis', 'final_field'),
    ('Final diagnosis: Mucopolysaccharidosis\nAnswer: MUCOPOLYSACCHARIDOSIS.', 'final_field'),
    ('## Final Diagnosis:\n\nFinal diagnosis: Mucopolysaccharidosis', 'final_field'),
    ('Answer:\nFinal diagnosis: Mucopolysaccharidosis', 'final_field'),
    ('```json\n{"answer":"Mucopolysaccharidosis"}\nFinal diagnosis: Mucopolysaccharidosis\n```', 'fenced_json'),
    ('{"final_diagnosis":"Mucopolysaccharidosis"}', 'json'),
    ('Final diagnosis: \\boxed{Mucopolysaccharidosis}', 'final_field'),
    ('An explanation of the obtained findings.\n\n{"answer":"Mucopolysaccharidosis"}', 'json'),
    ('<think>{"answer":"wrong"}</think>\n{"answer":"Mucopolysaccharidosis"}', 'json'),
    ('{"answer":"Mucopolysaccharidosis"', 'json_missing_closing_brace'),
    ('{"answer":"Mucopolysaccharidosis}', 'json_missing_closing_quote'),
    ('```json\n{"answer":"Mucopolysaccharidosis}\n```', 'json_missing_closing_quote'),
])
@pytest.mark.parametrize('metric', ['answer_concentration', 'semantic_concentration', 'oracle_similarity'])
def test_explicit_answer_recovery(modules, body, method, metric):
    sample = modules.metrics.parse_sample({'content': body}, metric)
    assert sample.error is None
    assert modules.metrics.normalize_answer(sample.answer) == 'mucopolysaccharidosis'
    assert sample.extraction_method == method


@pytest.mark.parametrize('body', [
    '{"answer":"A"}\nFinal diagnosis: B',
    '{"answer":"MPS I"}\nFinal diagnosis: Hurler syndrome',  # no synonym adjudication
    'Final diagnosis: A\nAnswer: B',
    '{"answer":"A","answer":"B"}',
    '{"answer":"A","answer":"A"}',
    '{"answer":"A"}\n{"answer":"B"}',
    '{"answer":"A"}\n{"answer":"A"}',
    '[{"answer":"A"}]',
    '[\n{"answer":"A"}\n]',
    '{"wrapper":{"answer":"A"}}',
    '{"answer":["A","B"]}',
    '{"answer":null}',
    '{"answer":true}',
    '{"answer":""}',
    '{"answer":"A","extra":"B"}',
    '{"answer":"A',  # no closing quote or brace: do not guess completeness
    '{"answer":"A\\}',  # incomplete escape
    '{"answer":"A",}',
    '{"answer":"A"}\n}',
    '{"answer":"A", "evidence_sufficiency":',
    '```json\n{"answer":"A"}',
    '<think>{"answer":"A"}',
    '<think>{"answer":"A"}</think>',
    '<tool_call>\n{"answer":"A"}\n</tool_call>',
    '<function=analyze_images>\n{"answer":"A"}',
    'The most likely diagnosis is A.',
    'Final diagnosis:',
])
def test_conflicts_ambiguous_structures_and_unlabeled_prose_stay_invalid(modules, body):
    sample = modules.metrics.parse_sample({'content': body}, 'answer_concentration')
    assert sample.error and sample.answer is None


def test_reasoning_cannot_override_final_body(modules):
    sample = modules.metrics.parse_sample({
        'content': '{"answer":"A"}', 'reasoning_content': '{"answer":"B"}'}, 'answer_concentration')
    assert sample.answer == 'A'
    for message in [None, [], 'A', {'content': None, 'reasoning_content': '{"answer":"A"}'},
                    {'content': '{"answer":"A"}', 'role': 'tool'},
                    {'content': '{"answer":"A"}', 'tool_calls': [{}]}]:
        assert modules.metrics.parse_sample(message, 'answer_concentration').error


def test_evidence_score_remains_mandatory_numeric_and_unrepaired(modules):
    m = modules.metrics
    body = 'An explanation.\n```json\n{"answer":"A","evidence_sufficiency":9.5}\n```\nFinal diagnosis: A'
    sample = m.parse_sample({'content': body}, 'evidence_sufficiency')
    assert sample.answer == 'A' and sample.evidence_sufficiency == 9.5 and not sample.error
    for body in ['Final diagnosis: A', '{"answer":"A"}',
                 '{"answer":"A","evidence_sufficiency":9',
                 '{"answer":"A","evidence_sufficiency":9,"evidence_sufficiency":9}',
                 '{"answer":"A","evidence_sufficiency":9}\nFinal diagnosis: B']:
        assert m.parse_sample({'content': body}, 'evidence_sufficiency').error


def test_answer_text_is_not_shortened_or_replaced_with_a_synonym(modules):
    answer = 'Mucopolysaccharidosis (likely Hurler syndrome / MPS I-H)'
    sample = modules.metrics.parse_sample({'content': json.dumps({'answer': answer})}, 'semantic_concentration')
    assert sample.answer == answer
    result = modules.metrics.aggregate_samples('answer_concentration', [sample, modules.metrics.Sample(error='missing')])
    assert result['score'] == .5 and result['invalid_samples'] == 1
    assert result['answer_parser_version'] == modules.metrics.ANSWER_PARSER_VERSION
    assert result['samples'][0]['extraction_method'] == 'json'


@pytest.mark.parametrize('text,expected',[
    ('Literature [1] and [image-2].\n## Final Diagnosis:\n\nFinal diagnosis: Pyogenic brain abscess','Pyogenic brain abscess'),
    ('Final diagnosis: A\nFinal Diagnosis: A.','A'),
    ('## Final diagnosis:\n**A**','A'),
    ('Final answer: \\boxed{\\text{A}}','A'),
    ('\\boxed{A}','A'),
    ('{"final_answer":"A"}','A'),
    ('{"answer":"A"}\nFinal diagnosis: B','B'),
    ('Final diagnosis: A\nFinal diagnosis: B',None),
    ('The most likely diagnosis is A.','A'),
    ('<think>Final diagnosis: A</think>',None),
    ('<tool_call>Final diagnosis: A</tool_call>',None),
    ('Final diagnosis:',None),
])
def test_agent_final_report_prefers_the_final_line_and_recognizes_diagnosis_statements(modules,text,expected):
    assert modules.metrics.extract_final_answer(text)==expected
    assert modules.core.final_diagnosis(text)==expected


@pytest.mark.parametrize('body',[
    '## Final Diagnosis:\nFinal diagnosis: A\nEvidence sufficiency: 7.5',
    'Final diagnosis: A\nevidence_sufficiency: 7.5/10',
    '{"Final diagnosis":"A","Evidence sufficiency":7.5}',
    '```json\n{"answer":"A","evidence_sufficiency":7.5}\nFinal diagnosis: A\n```',
])
def test_explicit_evidence_text_and_redundant_fenced_fields(modules,body):
    sample=modules.metrics.parse_sample({'content':body},'evidence_sufficiency')
    assert not sample.error and sample.answer=='A' and sample.evidence_sufficiency==7.5


@pytest.mark.parametrize('body',[
    'Final diagnosis: A\nEvidence sufficiency: 11',
    'Final diagnosis: A\nEvidence sufficiency: 7\nEvidence sufficiency: 8',
    '{"answer":"A","evidence_sufficiency":7}\nEvidence sufficiency: 8',
    '```json\n{"answer":"A"}\nFinal diagnosis: B\n```',
    '{"answer":"A","final_diagnosis":"B"}',
])
def test_robust_parsing_still_refuses_conflicting_answers_or_scores(modules,body):
    assert modules.metrics.parse_sample({'content':body},'evidence_sufficiency').error
