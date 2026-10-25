# MedHEB similar-image retrieval

Load `src/ama/image_search_tools.py` with AMA's `--tools` option. The DGX service
encodes query images with `google/medsiglip-448` (1152-dimensional, L2-normalized
vectors), searches similar training images in Qdrant, and returns their paired
original reports. Reports are stored text, not text embeddings. AMA needs only
the HTTP client; it does not install the encoder or connect to Qdrant.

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
returning the live `gallery_size`; it does not read NAS query images or assess
retrieval quality. The tool does not call health before every search.

```bash
curl --noproxy '*' http://127.0.0.1:18766/health
```

## Dataset-bound queries

AMA calls `make_tools(dataset_dir, episode_id)` for each episode. For a single-turn
image episode the registered function is:

```python
image_search(image_id, top_k=5)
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
the original `image_search(image_path, top_k=5)` tool. `image_path` must be an actual
server-prepared JPEG path, not an AMA-local artifact, URL or Base64. The HTTP
function `image_search(image_path, top_k=5)` also remains available to Python callers.

In both modes `top_k` is an integer from 1 to 10, default 5. The HTTP request stays
`POST /search/image` with only `image_path` and `top_k`, plus `X-API-Key`. Registering
the tool makes it available; the model decides whether to call it.

## Results and current service scope

Results preserve original report text/newlines, image/report provenance, string
study/image IDs, train split, cosine score and evidence ID. The complete JSON,
including runtime dataset, collection, gallery size and scope fields, becomes tool
text. Unique `mimic-train:<study_id>` IDs are registered for citations. Multiple
images from one study remain separate results. There may be 0 to `top_k` matches.

Report provenance accepts relative paths and
`archive:mimic-cxr-reports.zip!/files/...txt`. The client validates the archive and
member paths but never opens them. Reports are already inline; provenance is not
a URL or local attachment. `ToolResult.images` remains empty.

The current DGX API queries the growing MIMIC train collection
`mimic_train_medsiglip448_9cea28a_cpu_bf16_expanded_v1`. It is no longer limited to
the original 32-case demo. Other dataset collections are not automatically searched;
there is currently no dataset selector. Read runtime `collection`, `gallery_size`
and `scope`; freeze the gallery version for controlled evaluation.

Train-only, same-patient and identical-image exclusions are required. The client
checks flags, patient IDs, result identity, score range/order and result count.
Identical-image filtering is enforced by the server and cannot be recomputed from
this response alone. Cosine scores are not diagnostic confidence. Other patients'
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
