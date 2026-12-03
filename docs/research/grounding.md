# Grounding interface

Grounding gives each recorded assertion its own evidence IDs. A single Agent can cite
evidence from its inputs and ordinary tools. When a task delegates research, a sealed
delivery can release citable evidence to the main Agent.

This proposal defines payloads and tests. Tool registration, run recording, replay,
CLI integration and scoring are follow-up changes.

## Agent payloads

| Interface | Caller and input | Output and validation |
| --- | --- | --- |
| `record_claims(claims)` | The main Agent or research child submits a list of assertions. Each has a nonblank `claim` and an `evidence_ids` array of exact IDs from the request that produced the assertion. | Success returns `recorded` and one new claim evidence ID per input item, in order. A later request may cite an ID after that ID has been released to its caller. Malformed payloads fail contract validation. |
| `GroundedReply.to_decision(turn_id)` | The runner converts the canonical reply. `answer.value` has the dataset-defined JSON type. `answer.evidence_ids` and each reasoning item's `evidence_ids` are required arrays and may be empty. | Returns the existing `Decision`. The answer value is kept intact, citations are deduplicated in order, and reasoning text becomes `reasoning_summary`. The existing decision validation still checks that all cited IDs are visible to the caller and that an abstention carries no citations. |

For example, a tool releases `exam:e1`. A subsequent call to `record_claims`
can pass these arguments.

```json
{"claims": [{"claim": "The examination supports the diagnosis.", "evidence_ids": ["exam:e1"]}]}
```

An example success payload is `{"recorded": 1, "evidence_ids": ["claim:c1"]}`.
Once a request receives `claim:c1`, its final reply can use this shape.

```json
{
  "answer": {"value": {"diagnosis": "Acute appendicitis"}, "evidence_ids": ["claim:c1"]},
  "reasoning": [{"text": "The examination supports the diagnosis.", "evidence_ids": ["exam:e1"]}]
}
```

The MIMIC-CDM scorer still reads `decision.answer.diagnosis`. If an ID is unknown
or has yet to be released to the caller, the decision is invalid. For a recorded
intermediate assertion, the submitted references remain available for audit.
A visible ID establishes availability in that request. Semantic support is assessed
by the later evaluation implementation.

## Offline evaluation entry point

The planned entry point is `ama eval <RUN_DIR> --grounding`. This interface PR
defines the evaluator boundary. A later PR will wire the flag to add a replay
pass to the standard evaluation. The dataset scorer continues to write
`<RUN_DIR>/metrics.json`.

Pass the directory printed by `ama run`. The evaluator starts at
`<RUN_DIR>/manifest.json` to identify the run and its Grounding schema. A schema 2
run also provides `<RUN_DIR>/grounding/events.jsonl` and the referenced request
and source bytes under `<RUN_DIR>/grounding/blobs/`. The Grounding replay reads
those artifacts. The dataset scorer separately uses `decisions.jsonl` and the
dataset's `targets.jsonl` and `eval.json`.

The CLI will pass the run directory to `GroundingEvaluator` and write a separate
`<RUN_DIR>/grounding/review.json`. The report contract defines `run_id`,
`review_status` and `review_reason`. Scoring fields are reserved for later review.
A missing or invalid manifest is an input error.

| `review_status` | When to return it |
| --- | --- |
| `replay_only` | Deterministic replay completed. |
| `not_recorded` | The run manifest does not declare Grounding records. Return a reason. |
| `incomplete` | The declared schema is unsupported or the required records are missing or invalid. Return a reason. |

The [Python contracts](../../src/ama/evidence/contracts.py) define the payloads.
The [contract tests](../../tests/research/test_grounding_contracts.py) use
synthetic inputs for payload validation, citation visibility, unavailable
records and compatibility with the current MIMIC-CDM scorer.
