"""Frozen SLAKE string-answer Decision prompt used by the model comparison."""

SLAKE_STRING_ANSWER_PROMPT = '''After reviewing the evidence and using tools as needed, return one JSON object:
{"turn_id": "current turn ID", "answer": "short answer", "citations": ["exact evidence IDs"],
 "reasoning_summary": "A concise evidence-based explanation of the conclusion."}
Replace answer with the task answer using the fields described by the dataset. Use exactly the four
envelope fields shown. Use the actual turn ID and evidence IDs provided in the conversation.
Write a 2–4 sentence reasoning summary connecting the conclusion to cited findings, not an internal
reasoning transcript. Put it inside reasoning_summary, with no prose or code fences outside JSON.
Cite only exact IDs released in observations or listed as citeable by successful tool results.
An imaging catalog does not release report findings. Do not guess or abbreviate IDs.
For abstention use answer=null, citations=[], and explain the uncertainty in reasoning_summary.'''
