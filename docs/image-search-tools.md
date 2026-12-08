# MedHEB similar-image retrieval

AMA's `image_search` tool queries the MedHEB HTTP service with the prepared
server path for an image from the current episode. The service encodes that
image with MedSigLIP-448 and uses Qdrant to retrieve similar training images and
their original reports, labels or question–answer annotations. The query request
carries the server path. Qdrant and the encoder run on the service host.

## Configure and run

- `MEDHEB_SEARCH_URL` is the service URL. The default is `http://127.0.0.1:8766`.
  If the service only listens on DGX loopback, forward the port with
  `ssh -N -L 18766:127.0.0.1:8766 DGX_HOST` and use `http://127.0.0.1:18766`.
- Supply `MEDHEB_SEARCH_KEY` or a protected `MEDHEB_SEARCH_KEY_FILE`.
- Set `MEDHEB_QUERY_LOOKUP` to the trusted JSON mapping from the exact SHA-256 of
  each local image to its prepared server JPEG path. Ask the service maintainer
  for the mapping and store it with the private experiment inputs.

The mapping key is a 64-character lowercase SHA-256 digest. The value follows
`files/pXX/pPATIENT/sSTUDY/IMAGE.jpg`. Any resizing or re-encoding changes the
digest. A view with no matching digest returns `query_not_prepared`; other
mapped views remain usable. Use a single-turn image episode. The binding reads
its image files and episode metadata. Reference targets stay in the evaluator.

```bash
curl --noproxy '*' "$MEDHEB_SEARCH_URL/health"
ama chat /path/to/dataset --episode EPISODE_ID --model MODEL \
  --tools src/ama/image_search_tools.py
```

The registered interface is
`image_search(image_id, top_k=5, dataset=None, modality=None)`.
`image_id` is a current observation ID, `top_k` is an integer from 1 to 10, and
the source selectors intersect when both are set. A request without selectors
uses the MIMIC-CXR training collection. A scoped request requires the v2 API so
the client can verify that the requested source was applied.

## Choose a retrieval mode

| Mode | Behavior |
| --- | --- |
| `off` | Disable `image_search`; other tools remain available. |
| `tool` | Expose the search tool for model-controlled calls. |
| `prefetch` | Search each image in the observation once and pass references as context before the model responds. |

With `--retrieval-config`, fixed arguments are hidden from the tool schema and
the model cannot override them. Set only the keys you want to fix.

```json
{"dataset":"MIMIC-CXR-JPG","modality":"xray","top_k":3}
```

```bash
ama run /path/to/dataset --split test --model MODEL \
  --tools src/ama/image_search_tools.py --retrieval-mode tool \
  --retrieval-config retrieval.json --max-calls 8
```

For a no-retrieval baseline, use `--retrieval-mode off` and omit the retrieval
config. Use `prefetch` with the same config for the third condition. Keep the
cases, model and model-call budget fixed across arms. A model-controlled
search needs enough model calls for the tool round trip and final Decision.
The MIMIC-CXR shell wrapper accepts an explicit `MAX_CALLS` override.

Explicit retrieval modes and fixed arguments require serial runs without
recovery, resume or a run-wide time budget. Tool and prefetch modes use the
local `--tools` adapter. In chat, prefetch runs once per dataset observation.

## Read and verify results

Results carry the original annotations, source scope, cosine scores and
citeable evidence IDs. For MIMIC reports the ID is `mimic-train:<study_id>`.
The client checks train split, requested scopes and MIMIC patient/image
exclusions. The v2 response also supplies image and pixel hashes for duplicate
checks. An unsuccessful lookup or an invalid response provides no evidence IDs.
The service is responsible for preparing the query images and constructing the
reference index. Cosine similarity orders references from other cases.

The selected configuration appears in the run manifest. Prefetch records each
request in `retrieval_prefetch` and registers successful evidence through the
same evidence-release mechanism used by tool calls. Review tool errors and
actual references in the run records. Those records can contain private reports.

```bash
python -m pytest -q tests/test_image_search_tools.py tests/test_retrieval.py
```

The optional live probe verifies one mapped query against a configured service,
using a test model. Set `MEDHEB_LIVE_DATASET` and `MEDHEB_LIVE_EPISODE`, then run
`RUN_MEDHEB_LIVE_TESTS=1 python -m pytest -q tests/test_image_search_live.py`.

The original benchmark discussion records the MIMIC-CXR retrieval experiments.
[PR #21](https://github.com/Algnite-Solutions/aignite-medical-harness/pull/21)

The original branch snapshot also holds the separate operational and experiment
material. [Query preparation](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/docs/medheb-query-preparation.md) · [Experiment driver](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/docs/medheb-retrieval-experiments.md) · [Batch/MRI prototypes](https://github.com/Algnite-Solutions/aignite-medical-harness/blob/19f977b937f9fa2dec2c53350ae1a89a2537b7b7/examples/medheb_backend/README.md)
