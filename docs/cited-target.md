# Cited factual support in reasoning summaries

Use this opt-in protocol to measure how often one cited record supports a factual
target in the agent's reasoning. Keep results separate from the original
received-evidence pilot. The input, evidence boundary and denominator all differ.

```sh
python scripts/eval_grounding.py --run-dir "$RUN" --protocol cited_target_v1 --structured-output
```

For dimension-based evaluation, set the grounding entry in eval.json.

```json
{
  "grounding": {
    "enabled": true,
    "judge_model": "dgx-qwen36-judge",
    "protocol": "cited_target_v1",
    "structured_output": true
  }
}
```

The default remains `received_atomic_v0`. Use a chat judge with strict JSON
schema support. Both stages use the configured model settings. Allow enough
tokens for extraction. Each summary costs one extraction plus one request per
located target. The script parallelizes trajectories and processes each
trajectory's targets in order.

## What the judge sees

1. The extractor reads the original reasoning summary alone. It returns
   ordered block prefixes and typed, verbatim targets. Offsets are zero-based
   Unicode character positions with an exclusive end. A target must be unique
   within its recovered block or unique across the full summary. Repeated
   proposals at the same offset count once. Inspect skipped IDs and block
   starts in results.jsonl.
2. Each verifier request marks just one target in the full summary and
   repeats the focus. It omits the extraction label, other target annotations,
   submitted final answer and reference diagnosis. Only released, cited
   text lines and laboratory rows are eligible. A panel citation admits its
   rows. A row citation admits that row. Images and unresolved IDs are
   recorded separately. The adapter covers AMA's five-part HPI and the
   AgentClinic and MIMIC-CDM tool formats.
3. The verifier independently classifies the target and selects at most one
   record. S requires full support, C an explicit contradiction, and U covers
   missing, incomplete or ambiguous evidence. An inference can have a candidate
   premise and receives null support. Either stage calling a target inferential
   defers it. Guideline-based inference assessment remains separate.

## Reading the output

For this protocol facts.jsonl contains one row per located target including
deferred and invalid targets. Use early, statement_type, support, gated_support,
evidence_id, citation and issue to audit the decision. The exams table is empty.
Treat these files as sensitive because focus includes verbatim submitted text.

The score is S / (S + C + U) over valid targets classified as factual twice.
A missing submission, empty summary or all-deferred decision has no score.
A failed extraction, zero located targets or any invalid verification marks a
decision incomplete and suppresses its decision and trajectory scores.
Aggregate valid_target_precision includes valid targets from partially failed
decisions. Read it alongside incomplete, invalid, proposed, located and deferred
counts. A high rate says nothing about omitted claims or diagnostic correctness.
