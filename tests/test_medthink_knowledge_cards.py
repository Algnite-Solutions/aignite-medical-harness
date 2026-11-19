import importlib.util
from pathlib import Path

def test_card_is_verbatim_background_not_patient_evidence_and_preserves_history():
    path=Path(__file__).resolve().parents[1]/'scripts/medthink_knowledge_cards.py'
    spec=importlib.util.spec_from_file_location('card_experiment',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    before=[{'role':'system','content':'SYSTEM'},{'role':'user','content':'CASE and image-1'}]
    card='The model was uncertain about the definition. This original content must not be corrected.'
    after=module.inject_card(before,'Disease Alpha',card)
    assert before[1]['content']=='CASE and image-1'
    assert after[0]==before[0] and after[1]['content'].startswith(before[1]['content'])
    assert card in after[1]['content'] and 'Disease: Disease Alpha' in after[1]['content']
    assert 'not a patient observation or a confirmed diagnosis' in after[1]['content']
    assert len(after)==2 and not any(isinstance(m['content'],list) for m in after)
