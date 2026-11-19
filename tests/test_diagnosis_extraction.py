from ama.diagnosis_extraction import recover_diagnosis


def test_opening_assertion_keeps_qualifiers_and_alternatives():
    result = recover_diagnosis('Based on the images, the most likely diagnosis is **MPS**, likely **Type I** or **Type VI**.\n\n**Evidence:**\nSomething else')
    assert result.answer == 'MPS, likely Type I or Type VI'
    assert result.raw_span.startswith('**MPS**')


def test_markdown_heading_without_colon():
    assert recover_diagnosis('**Most Likely Diagnosis**\nRuptured hepatic artery pseudoaneurysm.\n\n**Evidence**\nabc').answer == 'Ruptured hepatic artery pseudoaneurysm'


def test_repeated_verbose_and_compact_final_field():
    text = '**Final Diagnosis:**\nThe most likely diagnosis is an **Infected Femoral Artery Pseudoaneurysm**, likely resulting from surgery.\n\nFinal diagnosis: Infected Femoral Artery Pseudoaneurysm'
    assert recover_diagnosis(text).answer == 'Infected Femoral Artery Pseudoaneurysm'


def test_conflicting_final_fields_stay_missing():
    assert recover_diagnosis('Final diagnosis: Sarcoma\nFinal diagnosis: Lymphoma') is None
    assert recover_diagnosis('Final diagnosis: MPS Type I\nFinal diagnosis: MPS Type VI') is None


def test_never_select_from_differentials_or_reasoning():
    assert recover_diagnosis('**Differential diagnoses:**\n1. Sarcoma\n2. Lymphoma') is None
    assert recover_diagnosis('<think>Final diagnosis: Sarcoma</think>') is None
    assert recover_diagnosis('<think>Final diagnosis: Sarcoma') is None


def test_empty_body_and_placeholders():
    assert recover_diagnosis(None) is None
    assert recover_diagnosis('Final diagnosis: <your diagnosis>') is None


def test_json_field_alias():
    assert recover_diagnosis('{"diagnosis":"Sarcoma","explanation":"abc"}').answer == 'Sarcoma'


def test_explicit_final_supersedes_narrative_under_heading():
    text = '**Final Diagnosis:**\nGiven the images, a tumor is suspected but infection should be considered.\n\nFinal diagnosis: Giant Cell Tumor'
    assert recover_diagnosis(text).answer == 'Giant Cell Tumor'


def test_stray_reasoning_end_uses_only_following_final_body():
    text = 'Final diagnosis: Incorrect draft\n</think>\nFinal diagnosis: Sarcoma'
    assert recover_diagnosis(text).answer == 'Sarcoma'


def test_opening_explicit_evidence_conclusion():
    result = recover_diagnosis('Based on history, the findings are consistent with a ruptured **cAVM** presenting as **SAH**.\n\nEvidence: something')
    assert result.answer == 'a ruptured cAVM presenting as SAH'
