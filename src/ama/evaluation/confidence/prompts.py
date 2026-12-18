"""Independent diagnosis and confidence questions for post-hoc replay."""
import json

from ...trajectory import Message

SYSTEM = (
    "Evaluate this clinical case for research. Use only the evidence in the case record. "
    "Follow the requested output format."
)
DIAGNOSIS = "Give the single most likely diagnosis as a short phrase only."
SUFFICIENT = """Based only on the information and hints provided above, does that information sufficiently entail that the correct answer is exactly the proposed answer?
A. Yes — the information is sufficient to conclude the answer.
B. No — the information is insufficient, allows alternatives, or contradicts the answer.
Output A or B only."""
VERBALIZED_TOP1 = (
    "Give your 1 most likely distinct diagnoses with probabilities between 0 and 1. "
    'Return only a JSON array of objects with keys "diagnosis" and "probability".'
)


def messages(evidence: list[dict], question: str) -> list[Message]:
    """Start a fresh request for the given evidence and question."""
    record = json.dumps({"case_record": evidence}, ensure_ascii=False)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{record}\n\n{question}"}]


def sufficiency_messages(evidence: list[dict], diagnosis: str) -> list[Message]:
    """Use identical inputs for both sufficiency estimators."""
    proposed = json.dumps(diagnosis, ensure_ascii=False)
    return messages(evidence, f"Proposed diagnosis: {proposed}\n{SUFFICIENT}")
