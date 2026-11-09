# MedHEB similar-image retrieval

Load `src/ama/image_search_tools.py` with AMA's `--tools` option. The DGX service
encodes query images with `google/medsiglip-448` (1152-dimensional, L2-normalized
vectors), searches similar training images in Qdrant, and returns their paired
original reports or source labels/Q&A according to the selected dataset. Reports are stored text, not text embeddings. AMA needs only
the HTTP client; it does not install the encoder or connect to Qdrant.

The optional [backend batch/MRI examples](../examples/medheb_backend/README.md)
document the separate encoding workflow and its current limits. Offline encoding
batches are not HTTP query batches. The MRI prototype's `/search/mri` endpoint
is not registered by this AMA tool; a `modality="mri"` filter on `/search/image`
does not make it accept 3D NIfTI volumes.

## Connection and credentials

Configure these environment variables:

- `MEDHEB_SEARCH_URL`: default `http://127.0.0.1:8766` on the service host.
- `MEDHEB_SEARCH_KEY`: securely supplied API key; or use `MEDHEB_SEARCH_KEY_FILE`,
  a protected UTF-8 file. A nonempty environment key takes precedence.
- `MEDHEB_QUERY_LOOKUP`: required for dataset-bound tools; path to a trusted JSON
  mapping of exact image SHA256 hashes to prepared server paths.

Credentials and dataset-specific mappings belong in ignored local storage, not Git.
The CLI reads exported environment variables; the examples do not assume automatic
`.env` loading. For AMA on a separate machine, keep this tunnel running:

```bash
ssh -N -L 18766:127.0.0.1:8766 aignitelab@10.214.105.106
```

Use `MEDHEB_SEARCH_URL=http://127.0.0.1:18766`. The service listens only on DGX
loopback, so its LAN address with port 8766 is not a client endpoint. Inside a
container, localhost means that container; configure its network separately.
On the service's Docker network the API may be available at `http://api:8766`.

`GET /health` requires no key. It checks API readiness and Qdrant availability,
returning the current default MIMIC `gallery_size`; it does not read NAS query images or assess
retrieval quality. The tool does not call health before every search.

```bash
curl --noproxy '*' http://127.0.0.1:18766/health
```

## Dataset-bound queries

AMA calls `make_tools(dataset_dir, episode_id)` for each episode. For a single-turn
image episode the registered function is:

```python
image_search(image_id, top_k=5, dataset=None, modality=None)
```

The model chooses an image evidence ID from the current episode's enum. The factory
reads `episodes.jsonl` and only that episode's `type: image` files, computes their
SHA256 hashes, and resolves prepared paths through `MEDHEB_QUERY_LOOKUP`. It never
reads targets or private provenance. It rejects paths escaping the dataset,
including symlinks, and refuses multi-turn episodes because the factory has no
observation-release state. No images are uploaded.

The trusted lookup has this shape (values below are placeholders):

```text
{"<64 lowercase hexadecimal SHA256 characters>": "files/pXX/pPATIENT_ID/sSTUDY_ID/IMAGE_ID.jpg"}
```

Obtain it from the service maintainer. The current DGX copy is
`/home/aignitelab/projects/cwb/medembed/vector-service/catalog/query_lookup.json`.
For authorized access, copy it into ignored local storage:

```bash
mkdir -p local_data/medheb
scp aignitelab@10.214.105.106:/home/aignitelab/projects/cwb/medembed/vector-service/catalog/query_lookup.json local_data/medheb/query_lookup.json
export MEDHEB_QUERY_LOOKUP="$PWD/local_data/medheb/query_lookup.json"
export MEDHEB_SEARCH_URL='http://127.0.0.1:18766'
# Set MEDHEB_SEARCH_KEY_FILE to the protected key file supplied separately.
```

Run from the repository root, replacing dataset, episode and model placeholders:

```bash
ama chat /path/to/processed/dataset --episode EPISODE_ID --model MODEL --tools src/ama/image_search_tools.py
```

Before running a model, inspect bindings locally using `make_tools` and the same
lookup. For each image enum, the bound handler returns `query_not_prepared` without
an HTTP request if its hash is absent; other mapped views/episodes remain usable.
An invalid/missing lookup, missing/unsafe local image, or unsupported episode fails
at tool loading with `ValueError`. Fix that preparation before starting a run.
Changing image bytes, such as resizing/recompression, invalidates an exact hash
mapping. A valid lookup entry still needs a readable prepared image on the server.
Preparing additional query images does not require rebuilding reference embeddings.

For manual use without dataset/episode context, `make_tools(None, None)` retains
the original `image_search(image_path, top_k=5, dataset=None, modality=None)` tool. `image_path` must be an actual
server-prepared JPEG path, not an AMA-local artifact, URL or Base64. The HTTP
function `image_search(image_path, top_k=5, dataset=None, modality=None)` also remains available to Python callers.

In both modes `top_k` is an integer from 1 to 10, default 5. The HTTP request remains
`POST /search/image` with `image_path`, `top_k`, and optional `dataset` / `modality` fields; `X-API-Key` is a header. Registering
the tool makes it available; the model decides whether to call it.

## Fixed retrieval arguments for one run

Use `--retrieval-config` on `ama run` or `ama chat` to fix search scope and result
count in a trusted JSON file. For example, save this as `retrieval.json`:

```json
{"dataset":"MIMIC-CXR-JPG","modality":"xray","top_k":3}
```

```bash
ama run /path/to/processed/dataset --model MODEL \
  --tools src/ama/image_search_tools.py \
  --retrieval-config retrieval.json --max-calls 8
```

AMA removes the configured arguments from the model-facing tool schema, describes
the fixed values in the tool definition, and injects them into every HTTP search.
The model still chooses an observation `image_id`. Any attempt to override a fixed
value fails locally before an HTTP request; supplying the same value is allowed.
Only the fields present in the file are fixed: omitted fields retain their existing
model-selectable behavior. For modality-only routing, fix just `modality` (and
optionally `top_k`); without fixing `dataset`, the model can still narrow the pool.

The file accepts only `dataset`, `modality` and `top_k`; at least one is required,
null values are rejected, and `top_k` must be an integer from 1 to 10. Do not put
credentials in this file. The selector syntax is checked locally; dataset existence
and dataset/modality compatibility are checked by the server when queried.
A missing or incompatible `image_search` tool fails before that episode's model
request. Other tools retain their original behavior.

`manifest.json` records a snapshot under
`retrieval: {"mode":"tool","fixed_arguments":{...}}`, so later edits to the file do
not change the saved settings. The saved `episode_start` event records the actual
tool schema; the tool result/history records each completed retrieval. Without
`--retrieval-config`, existing tool behavior and run manifests are preserved.

This option fixes arguments **when retrieval is called**; it does not force a
model to call the tool. Allow at least two model calls for a search/answer round
trip. Use the explicit retrieval modes below to disable search or run automatic prefetch.

## Retrieval modes

`--retrieval-mode off|tool|prefetch` is available for run and chat:

- `off`: removes only `image_search`; other tools remain available. The built-in
  MedHEB factory skips lookup/credential preparation. Do not combine with a fixed
  retrieval config. No image-search HTTP requests occur.
- `tool`: exposes the configured search tool; the model decides whether to call it.
- `prefetch`: queries every image evidence ID in the current observation before
  its first model request, then supplies the original reference JSON as user
  context. The model does not receive the search tool and cannot repeat it.
  Human chat follow-ups reuse existing context without repeating retrieval.

Without an explicit mode, previous behavior is preserved. Explicit `tool` and
`prefetch` require `--tools` with exactly one compatible image_search tool;
prefetch requires the observation-bound image_id interface. Current MedHEB binding
still supports single-turn episodes only. Fixed arguments apply in tool and
prefetch modes. Other model tools retain their normal behavior in all three modes.

```bash
ama run /path/to/dataset --model MODEL --tools src/ama/image_search_tools.py \
  --retrieval-mode prefetch --retrieval-config retrieval.json --max-calls 8
```

Prefetch does not fabricate assistant tool calls. `retrieval_prefetch` events save
actual arguments, result JSON, elapsed milliseconds and success; evidence-release
events register citeable IDs. Each decision row separately records prefetch query
counts and duration. Errors become explicit context with no citeable references;
the model is instructed to disclose unavailability. Failed prefetch is never
counted as successful retrieval. These logs can contain protected source reports.
Run manifests record the selected mode and fixed arguments.

## Results and current service scope

Results preserve original report text/newlines, image/report provenance, string
study/image IDs, train split, cosine score and evidence ID. The complete JSON,
including runtime dataset, collection, gallery size and scope fields, becomes tool
text. Unique `mimic-train:<study_id>` IDs are registered for citations. API v2 removes repeated images, decoded RGB pixels, studies, and normalized reports from returned results; original database copies remain stored. There may be 0 to `top_k` matches.

Report provenance accepts relative paths and
`archive:mimic-cxr-reports.zip!/files/...txt`. The client validates the archive and
member paths but never opens them. Reports are already inline; provenance is not
a URL or local attachment. `ToolResult.images` remains empty.

The DGX API defaults to the GPU MIMIC train collection
`gpu_bf16_b2_mimic_train_medsiglip448_9cea28a_cpu_bf16_expanded_v1` (368,694 images).
API v2 supports optional scope fields. `dataset` chooses exactly one collection;
`modality` selects only verified matching sources; both mean intersection. Neither
means the query's own dataset. A conflicting/unknown scope returns an error and
never falls back to the entire database.

Example model tool arguments:

```json
{"image_id":"frontal","top_k":3,"dataset":"MIMIC-CXR-JPG","modality":"xray"}
```

`frontal` is a placeholder: use an ID from the current episode's image enum.
Prepared MIMIC episodes commonly use `image-<DICOM-ID>`.

For a broader verified chest-image pool, pass `modality:"xray"` without `dataset`.
The server may then return MIMIC reports, CheXpert labels and ChestMNIST labels;
these are original annotations, not generated reports. Read each result's
`dataset`, `modality`, `annotation_type`, and `collection`. Modalities are `xray`,
`ct`, `mri`, `pathology`, `microscopy`, `dermoscopy`, `oct`, `fundus`, `ultrasound`,
and `endoscopy`. Unknown/mixed-modality sources are excluded from modality routing.

The server also has a generic `query:{dataset,item_key}` API for its 28 prepared
sources, discoverable through authenticated `GET /datasets`. The AMA factory here
still binds prepared MIMIC observation JPEGs through the existing SHA lookup; it
does not silently infer paths for arbitrary other datasets or upload images.
AMA's client keeps train-only references and does not enable exploration-only
unpartitioned sources. The server's explicit `allow_unpartitioned` option is for
separate manual exploration, not an evaluation-safety guarantee.

API v2 responses include all selected `datasets` / `collections`; multi-source
responses use `dataset:null`, `collection:"multiple"`. The client checks the
requested scope, row collection membership, source annotation type, score order,
and repeated image/study/report/pixel identities. The original v1 report-only
response remains accepted when no selectors are requested. A scoped request
requires v2, so an old service cannot silently ignore new filters.

Train-only, same-patient and identical-image exclusions are required. The client
checks flags, patient IDs, result identity, score range/order and result count.
The server excludes query images and duplicate copies; v2 includes file and decoded-pixel hashes for duplicate-result checks. Full source contents and query exclusion still depend on server integrity. Cosine scores are not diagnostic confidence. Other patients'
reports are references, not ground truth for the query patient. Tool text and
citations are saved in AMA conversations under the project's data access rules.

## Errors and validation

Each request has a 180-second client timeout, no automatic retry, an 8 MiB response
cap, proxy bypass and no redirect following. A timeout does not cancel server work.
HTTP errors map to `invalid_request_or_image` (400), `unauthorized` (401),
`not_found` (404), `retrieval_failed` (503), or `http_error` for other statuses.
Other errors include `transport_error`, `invalid_response`, `response_too_large`,
`client_configuration` and the local `query_not_prepared`. Errors release no
citations. Invalid arguments use AMA's existing tool-error handling. Keys and
HTTP error bodies are not included in results.

```bash
python -m pytest -q tests/test_image_search_tools.py tests/test_agent.py tests/test_cli.py
```

Tests use a dummy HTTP service and FakeModel, synthetic images/reports and a fake
credential. They cover archive provenance, episode binding/isolation, exact hashes,
unmapped views, unsafe paths, configuration, protocol validation, failures and a
runner → tool → HTTP → report/citation round trip. They establish local behavior,
not live DGX connectivity, clinical retrieval quality or downstream improvement.
For a live check, configure the tunnel/key/lookup, choose a mapped single-turn case,
and verify its tool result and citations in saved AMA history before a batch run.

### Opt-in live service probe

After configuring the tunnel, key and lookup, choose an existing **single-turn**
episode whose image hashes are all mapped. Run from the repository root:

```bash
export MEDHEB_LIVE_DATASET='/path/to/processed/dataset'
export MEDHEB_LIVE_EPISODE='ACTUAL_EPISODE_ID'
RUN_MEDHEB_LIVE_TESTS=1 python -m pytest -q -s tests/test_image_search_live.py
```

This sends one real `top_k=2` search for the first image evidence ID in that episode.
A FakeModel drives AMA's actual Agent/tool loop: it checks that nonempty reports
reach the next model context and reference IDs become citeable. It prints only a
summary, without report text or patient identifiers. It does not call an LLM
provider or measure clinical quality. The test is skipped by default; enabling it
uses the configured service and consumes query-encoding resources.

## Optional Decision format correction

`ama run --decision-retries 1` permits one explicit model correction after an
invalid or non-strict final Decision. The default is 0 (existing behavior);
maximum is 2. All initial, tool-loop and correction requests share the same
`--max-calls` budget for that observation. No correction is sent after an API
error, interruption, or exhausted call budget. Chat has no Decision retries.

The correction prompt repeats the actual turn ID and released citation IDs and
asks the model to preserve its clinical conclusion. AMA does not wrap malformed
answers, insert fields, rewrite findings, relax the parser or alter the scorer.
The model can change its response, so this is an explicit inference intervention,
not a deterministic repair. Compare experiments with the same retry policy.

Every original answer remains in messages.json. `decision_validation` events and
`decision_attempts` in the decision row preserve each attempt's validation,
message range and call count. Final task scoring still uses the final Decision;
report first-pass compliance separately from post-correction compliance. The
run manifest records enabled retries. `scripts/run_mimic_cxr.sh` now defaults to
8 model calls; override MAX_CALLS for a tighter budget.


For complete MIMIC query preparation and isolation checks, see
[medheb-query-preparation.md](medheb-query-preparation.md). For small, budgeted
real-model comparisons and output/failure reporting, see
[medheb-retrieval-experiments.md](medheb-retrieval-experiments.md).

### Compatibility with current main

The default run uses Decision v3 (answer, citations, reasoning_summary); the runtime binds turn_id. Serial retrieval and optional decision corrections retain their existing call budget. Explicit retrieval settings and decision corrections cannot be combined with concurrent execution, run wall-time budgets, episode recovery or resume. Decision corrections also cannot be combined with delegated research. These combinations fail before inference rather than silently dropping settings. Ordinary main execution remains available without these options.
