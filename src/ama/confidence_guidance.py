"""Shared confidence interpretation for the medical Agent's system prompt."""

LEGACY_PROBABILITY_GUIDANCE = (
    "Treat each tool's confidence as its estimated probability that the returned answer is correct "
    "for that query and image. During reasoning, explicitly consider this probability, the supporting "
    "observations, and the tool's applicability. Base your final conclusion on the reliability of the "
    "evidence. Give less weight to uncertain claims, examine material conflicts, and preserve uncertainty "
    "when support is insufficient. Do not promote tool hypotheses to confirmed facts or count correlated "
    "agreement as independent confirmation. Respect calibration limits: high confidence is not proof. "
    "Choose your own next action and briefly explain which evidence supports your conclusion and what "
    "uncertainty remains."
)

LEGACY_DESCRIPTION_GUIDANCE = (
    "Read confidence_details.target before interpreting each tool's confidence. The SII visual tool's "
    "confidence predicts the quality of its image description on a 0–1 grading scale; it is not an "
    "estimated probability that a diagnosis is correct. During reasoning, explicitly consider this score, the supporting "
    "observations, and the tool's applicability. Base your final conclusion on the reliability of the "
    "evidence. Give less weight to uncertain claims, examine material conflicts, and preserve uncertainty "
    "when support is insufficient. Do not promote tool hypotheses to confirmed facts or count correlated "
    "agreement as independent confirmation. Respect calibration limits: high confidence is not proof. "
    "Choose your own next action and briefly explain which evidence supports your conclusion and what "
    "uncertainty remains."
)


TOOL_CONFIDENCE_GUIDANCE = (
    "The image expert's confidence score (0–1) estimates how reliable its answer about the image is. "
    "Consider this score alongside the reported evidence when deciding what to inspect next "
    "and what conclusion to give."
)


def with_tool_confidence(system):
    # Migrate only the exact older built-in paragraphs in newly created sessions.
    # Saved historical prompts and user-written instructions remain untouched.
    system = system.replace(LEGACY_PROBABILITY_GUIDANCE, '').replace(LEGACY_DESCRIPTION_GUIDANCE, '').rstrip()
    if TOOL_CONFIDENCE_GUIDANCE in system:
        return system
    return system.rstrip()+'\n\n'+TOOL_CONFIDENCE_GUIDANCE
