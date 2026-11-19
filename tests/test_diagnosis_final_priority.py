from ama.diagnosis_extraction import recover_diagnosis

def test_final_heading_takes_same_priority_as_inline_final():
    text='### Most Likely Diagnosis:\nProvisional A\n\n### Final Diagnosis:\nCommitted B'
    assert recover_diagnosis(text).answer=='Committed B'

def test_two_conflicting_explicit_final_headings_still_rejected():
    assert recover_diagnosis('### Final diagnosis:\nA\n\n### Final diagnosis:\nB') is None

def test_final_label_on_next_line_preserves_complete_qualifiers():
    text='### Most likely diagnosis:\nSyndrome with explanatory qualifier\n\n### Final Diagnosis:\nSyndrome (including primary and secondary components)'
    assert recover_diagnosis(text).answer=='Syndrome (including primary and secondary components)'
