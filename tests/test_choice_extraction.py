import pytest
from ama.choice_extraction import recover_choice


@pytest.mark.parametrize('text,expected', [
    ('Reasoning about options A and B.\nFinal option: C', 'C'),
    ('### Final Answer\n\n**D**', 'D'),
    ('**Final option:** (B)', 'B'),
    ('Final option: E — a specific diagnosis', 'E'),
    ('```json\n{"answer":"A","analysis":"B is less likely"}\n```', 'A'),
    ('(C)', 'C'),
    ('The correct answer is **D**.', 'D'),
    ('<think>Final option: A</think>Final option: B', 'B'),
])
def test_clear_final_commitments(text, expected):
    assert recover_choice(text).answer == expected


@pytest.mark.parametrize('text', [
    'Final option: C or D',
    'Final option: C/D',
    'Final option: C\nFinal answer: D',
    '{"answer":"C","answer":"D"}',
    'Answer: A chronic inflammatory disease',
    'C seems possible, but D also fits.',
    'Final option: <A, B, C, D, E>',
    '<think>Final option: C',
])
def test_no_guessing_or_conflicting_fields(text):
    assert recover_choice(text) is None
