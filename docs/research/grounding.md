# Shared Grounding interfaces

An AMA run records which source version and location an evidence ID refers to,
which model request carried it, and which assertion cited it. Dataset and tool
adapters supply provenance. The shared reader checks it against the recorded
request. A separate evaluation stage can use that result to assess support.

## Interface and ownership

| Caller | Interface | Input and output |
| --- | --- | --- |
| Dataset or tool adapter | `EvidenceSource`, `Selector`, `SourceMapper` | Describe the delivered snapshot and its zero or more original locations. A mapper can verify locations using the reader's blob accessor. |
| Runner / recording runtime | `GroundingRecorder.store_blob(content)` and `append(episode_id, turn_id, agent_id, kind, **fields)` | The run-owned recorder stores exact bytes by SHA-256, assigns the run ID and next sequence, and returns the appended event ID. The runner supplies event fields, including delivery details when it builds the request. Dataset and tool adapters provide source metadata. |
| Agent and run adapter | `RecordClaimsRequest`, `RecordClaimsResult`, `GroundedReply.to_claims()` and `normalize(turn_id, visible)` | Validate tool and reply payloads, retain unit-level citations, and adapt the final reply through the existing V3 Decision normalizer. |
| Offline reader | `GroundingRecords(run_dir)`, `GroundingQuery.lookup(episode_id, claim_id)` | Read the ledger and return the claim, request status, cited bindings, and evidence matched to the recorded request payload. |
| Run-level evaluator | `review_grounding(run_dir, source_mapper=...)` | Run deterministic replay over recorded claims and return a JSON-serializable `GroundingReviewReport` with per-claim rows and run counts. |

The [Python models and validators](../../src/ama/evidence/records.py) are the
authoritative storage schema. The [query and report models](../../src/ama/evidence/review.py)
define the output. The tests write synthetic run files and exercise the public
reader. Live producer registration, CLI dispatch and model-based judging are
follow-up integration work.

## Sources and selectors

`EvidenceSource` has `material_id`, `sha256`, `media`, and a tagged `selector`.
`sha256` identifies exact snapshot bytes. `EvidenceOrigin` uses the same material
identity, digest and selector model for the original source. A source embeds
zero or more locations in `origins`. The reader validates a historical non-null
`origin` and converts it to a one-element list. A historical null maps to an
empty list. A record with both field names is invalid.

| Selector kind | Location and indexing |
| --- | --- |
| `whole` | The entire snapshot. |
| `text` | Half-open UTF-8 decoded character offsets `start` and `end`, plus `quote` and optional surrounding text. |
| `json` / `jsonl` | An RFC 6901 `pointer`. JSONL also carries a one-based `row`. |
| `table` | One-based `row` and optional one-based `column` and worksheet `sheet`. A missing or null column selects the whole row. The shared reader checks that the CSV row exists and checks cell bounds when a column is given. Worksheet locations use an adapter. |
| `image` | `size` as width and height, with an optional half-open `region` as left, top, right, bottom. A crop can carry `to_original` as six affine coefficients and the source can carry `original_image_sha256`. Both snapshots and the resulting region are checked before reporting the original coordinates. |
| `claim` | Another recorded assertion. The source carries `claim_event_id` and `derived_from`, and the blob contains its claim text and cited IDs. |

For historical `record`, `pdf_*`, and table selectors with `sheet`, the shared
reader checks the snapshot hash and reports `source_status=unsupported`.
`SourceMapper(source, read_blob)` returns a list of original locations whose
selectors the adapter has checked. `read_blob(sha256)` belongs to the current
reader and verifies the content digest. An empty list means the mapper has no
location to add. Replay checks the blob for each mapped location and combines
the results with any embedded locations. When both paths return the same
location, the mapper's selector check applies. If neither path supplies an
origin, replay can derive one from the recorded image transform.

Each entry in a binding's `origins` is an object with an `origin` and a
`status`. A verified digest and selector yield `resolved`. An embedded location
with verified bytes that still needs a format adapter is retained as
`unsupported`. An origin with missing or corrupt bytes or an invalid selector
is retained as `unavailable`. A mapper can also fail before it has a location
to return. A mapping error yields `unavailable`, and an unavailable format
dependency yields `unsupported`. The aggregate `origin_status` checks for
`unavailable`, then `unsupported`, then `resolved`, in that order, including
errors that occur before a location is returned. It is `not_mapped` when no
location or error was recorded. An unavailable origin in any matched binding
makes the report `incomplete`, even when other origins resolve. A verified
snapshot with locations that only lack format support can still yield a
`complete` report.

## Manifest, events and blobs

`manifest.json` supplies `run_id` and `episode_ids` plus the optional
`grounding_schema_version` and `grounding_events_sha256`. The latter is the
SHA-256 of the complete JSONL bytes. An absent Grounding version marks an
ordinary AMA run. Versions 1 and 2 use the same reader for the shared event
projection. Future recording integrations use version 2.

`grounding/events.jsonl` contains UTF-8 JSON objects, each ending in LF, with
`run_id`, `episode_id`, `turn_id`, `agent_id`, `seq`, `event_id`, and `kind`.
`seq` starts at 1 and `event_id` is `evt_<seq>`. `turn_id` may be null for events
without a dataset turn. The reader checks event order, episode scope and the
manifest digest when present. The fields below extend that common envelope.

| Event | Fields used by the shared reader |
| --- | --- |
| `release` | `evidence_id`, `source`, and wire binding. A tool release carries `tool_call_id` and `message_sha256`, with optional `attachment_sha256` and `handoff_id`. An observation release carries `marker`, `part_index`, `parts` and optional `image_digest`. |
| `model_request` | `protocol`, delivery `status`, `payload_sha256`, `releases` mapping evidence IDs to release event IDs, and `positions` mapping those events to zero-based indices in the request's `messages` or `input`. |
| `claim` | `claim`, `evidence_ids`, `request_id` (nullable), `stage`, and `index`. Optional `boxes` and `extensions` describe the unit. A v2 final unit can carry `part` and zero-based `sentence`. Intermediate assertions use `stage=process` with an omitted or null `part`. |
| `delegation` | `job_id` and `tool_call_id` for the parent request. |
| `handoff` | `job_id`, `delegation_id`, `tool_call_id`, `evidence_ids`, `submission_sha256`, and `response_sha256`. It connects the sealed child submission to the tool response returned to the parent. |

Claims with `stage=submission_attempt` record a child submission before it is
sealed. They remain available by claim ID for audit. The run-level review
counts recorded findings and skips submission attempts.

Other producer events retain their fields for audit. An `invalid_claims` event
with `stage=final` marks the report incomplete. The captured request, source,
sealed submission and related bytes reside at `grounding/blobs/<sha256>`.
Readers verify a blob digest before interpreting it.

PR #38 v1 records the assertions its Agents submitted, along with request and
source events. A v1 run can replay those claims and recorded handoffs. V2 can
also record final answer and reasoning units and expose earlier recorded claims
as evidence. If the v1 writer left no final units, the report contains only the
recorded assertions. `ledger_version` identifies the input version even though
both produce the same report schema. [PR #38](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/38)

## Claim payloads and V3 Decisions

`record_claims` takes at least one `{claim, evidence_ids}` item. Each evidence ID
is a nonblank string containing no whitespace. The result has `recorded` and
one distinct identifier per assertion in the same order. An Agent can cite a
new claim ID after the tool response carrying it has entered a later model
request. Identifiers are opaque, and the prefixes below are illustrative.

In a synthetic case the lab tool releases `lab:e1` and imaging releases
`image:e2`. The Agent records two intermediate findings.

```json
{"claims":[
  {"claim":"The lab result is above the supplied reference range.","evidence_ids":["lab:e1"]},
  {"claim":"The image shows an enlarged appendix.","evidence_ids":["image:e2"]}
]}
```

After the tool returns `{"recorded":2,"evidence_ids":["claim:c1","claim:c2"]}`
and those IDs are delivered, the Agent can cite the prior findings to support
a new synthesis. A reasoning sentence may still cite an original source when
it states a detail directly from that source.

```json
{
  "answer":{"value":{"label":"appendicitis"},"evidence_ids":["claim:c1","claim:c2"]},
  "reasoning":[
    {"text":"The lab and imaging findings support the same diagnosis.","evidence_ids":["claim:c1","claim:c2"]},
    {"text":"The image provides the anatomic location.","evidence_ids":["image:e2"],
     "boxes":[{"evidence_id":"image:e2","region":{"left":1,"top":2,"right":4,"bottom":6}}]}
  ]
}
```

`claim`, `text`, and `value` distinguish the existing tool arguments, reasoning
text, and dataset-defined JSON answer. `to_claims()` projects final units into
`ClaimUnit` with a common `claim` field, part and index. It keeps `boxes` and a
namespaced JSON `extensions` object on their reasoning unit. Each box names a
cited image and uses half-open integer pixel coordinates.

The reader also accepts historical v2 boxes as four finite coordinates,
`[left, top, right, bottom]`, and preserves fractional values in
`claim.boxes`. `legacy_box_image` reports `associated` and the evidence ID when
the replay resolves every cited snapshot and identifies exactly one image.
Otherwise it reports `unconfirmed` and retains the original coordinates.

Empty evidence lists retain assertions where the Agent supplied no citation,
including non-abstaining answers. An abstention uses `answer.value: null` and
empty evidence lists on every unit. The reply validator enforces this before
normalization. `normalize(turn_id, visible)` passes `answer`, `citations` and
`reasoning_summary` to `normalize_decision(..., version=3)`. AMA supplies the
turn ID. V3 reports unknown or unreleased IDs as invalid citations. The dataset
answer remains intact so MIMIC-CDM's `classification_top1` scorer can read
`decision.answer.label`.

## Query, report and proposed CLI behavior

**Evaluation entry point.** `ama eval <RUN_DIR>` is the single evaluation
command. The follow-up CLI integration will add `--grounding` as an opt-in mode
on that command.

**Grounding replay starts from `<RUN_DIR>/manifest.json`.** Its
`grounding_schema_version` selects the ledger reader and
`grounding_events_sha256` verifies `<RUN_DIR>/grounding/events.jsonl` when
present. The events reference content in `<RUN_DIR>/grounding/blobs/` by SHA-256.

**Standard task scoring** reads `<RUN_DIR>/decisions.jsonl` and uses the
manifest's `dataset_dir` to locate the dataset's `targets.jsonl` and `eval.json`
when available.

`lookup(episode_id, claim_id)` matches recorded bindings to the request
payload. It returns `claim`, `request_status`, `cited`, `received`, and
`unconfirmed_received_ids`. `cited` includes every submitted ID with visibility
`confirmed`, `not_visible`, or `unconfirmed`. For a verified captured request,
`received` contains the confirmed releases, including uncited ones. Each
binding includes release IDs, source validation status, original locations
with their own statuses, and claim and handoff links when available.

A request rebuilt from the local message history has `request_status=logical`.
Its matching releases remain in `received` with their sources, origins, and
handoff links. All cited and matched evidence has `visibility=unconfirmed`,
and all evidence IDs listed by the request appear in
`unconfirmed_received_ids`. A logical request used by a reviewed claim makes
the run report `incomplete`, with
`reason=request_logical` when no request is unavailable. An invalid or missing
request payload produces `request_status=unavailable`.

`GroundingReviewReport` defines the proposed `grounding/review.json`.
`schema_version` versions this report separately from `ledger_version`.
`summary` counts claims, submitted citations, citations confirmed against a
captured request, and confirmed citations whose delivered snapshots resolve.
The resolved count checks `source_status`. Original locations keep their
individual statuses and their own aggregate. `claims` contains the query
rows. `extensions` allows later
out-of-band metadata and scores while retaining the core report. A complete
report carries no failure reason. A missing or invalid manifest raises
`GroundingInputError`, with the exception chained to the original error.

Standard scoring writes `metrics.json`. With the proposed flag, the CLI runs
replay after successful standard scoring and writes `grounding/review.json`
with the following behavior.

| Result | Exit code | Files after this invocation |
| --- | --- | --- |
| Standard scoring and replay completed | 0 | `metrics.json` and a `complete` Grounding report. |
| Standard scoring succeeded and Grounding was absent or incomplete | 2 | `metrics.json` and a Grounding report with `not_recorded` or `incomplete` and its reason. Partial query rows remain available. |
| Manifest, standard scoring or report-write failure | 1 | A standard scoring failure stops before Grounding. A report-write failure leaves the already-written `metrics.json`. |

Plain `ama eval <RUN_DIR>` uses standard scoring. The flag and these exit-code
rules are proposed integration behavior for the follow-up CLI patch.
