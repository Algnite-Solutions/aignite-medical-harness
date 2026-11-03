# TotalSegmentator MRI service for AMA

Independent service and episode-scoped AMA tools, stacked on retrieval PR #21 head d8dd081.
No changes to AMA's public framework or existing retrieval collections.

## Model and scope

Official source pinned to [c59be95](https://github.com/wasserth/TotalSegmentator/tree/c59be95b839252dd993e1e32ff3369168d9f4eab), declaring 2.18.0.
Startup checks installed Git commit metadata, required checkpoints and a content hash of the
entire read-only weight bundle. Upstream lists total_mr and liver_lesions_mr under freely
available Apache-2.0 tasks. Default total_mr checks models 850/851 and uses 852 for automatic
liver cropping; liver_lesions_mr uses 589 and robust automatic liver cropping.
All four bundles come from the official v2.5.0-weights release. PyPI equivalence is not assumed.

[Organ paper](https://arxiv.org/abs/2405.19492v2) describes sequence-independent MRI segmentation.
[Lesion paper](https://doi.org/10.1007/s10278-025-01716-y) reports imperfect detection and overlap.
Their results are not accuracy evidence for this wrapper or our local data. DWI, T2 and
contrast phases retain actual sequence labels; equal performance is not promised.
This version does no diagnostic classification, cross-sequence propagation, radiomics,
manual ROI-driven preprocessing or vector indexing. liver_segments_mr is deferred.

## Architecture and failure modes

Trusted manifest: case ID -> sequence ID -> relative source path, MR modality and sequence.
Only explicit nonempty 3D NIfTI gzip inputs with mm units, trusted transforms, finite voxels,
consistent affine/spacing, at most 64M voxels and 512 MiB compressed bytes are accepted.
Modality comes from the operator-owned manifest; NIfTI alone cannot prove MRI acquisition.
POST bodies are bounded to 4096 bytes. Bearer authentication protects job and artifact APIs.
A bounded queue (two waiting) feeds one worker; only fixed task protocols can be submitted.
The worker snapshots input on SSD, hashes it, runs a separate inference process, validates
binary mask shape/affine/spacing, then produces full and cropped previews and statistics.
The input snapshot is removed afterward; predictions and provenance remain on SSD.

Volume in mL = foreground count * abs(det(affine[:3,:3])) / 1000, with mm geometry required.
Liver and lesion targets are explicit. Components are 26-connected foreground, no size
filtering; only the 20 largest component volumes are returned. Counts are not true lesions.
Nonempty masks return review_required; empty masks return empty_mask and do not exclude disease.
Errors return failed with processing stage and stable code; exception text/paths are suppressed.
Previews use native voxel axes with physical aspect ratio; they are not registered clinical views.
Crops retain 10-mm spacing-based margins and preserve geometry. No artificial ROI is used.

Cache keys include source content, model bundle, sequence, task and protocol (including limits,
threads, GPU allocation fraction and rendering version). Only complete results write cache
entries; artifact hashes are checked before reuse. Failed/partial outputs never count as success.
Model files must not change while running. Inference is not claimed bitwise deterministic.

Jobs are in memory (maximum 1000); restart loses polling state but preserves disk cache.
Resubmit after restart. Durable jobs, graceful in-flight shutdown and automatic retention are
not implemented. One token is one trusted service domain, not multi-tenant authorization.
Do not run multiple workers/replicas against the same output directory. Use local SSD outputs
and private local preview folders; do not commit images, masks, manifests, keys, weights or caches.

## API and configuration

Required server settings: MRI_INPUT_ROOT, MRI_OUTPUT_ROOT, MRI_MANIFEST, MRI_TOKEN_FILE,
TOTALSEG_WEIGHTS_PATH. The image sets TOTALSEG_HOME_DIR=/tmp/totalseg; usage telemetry is
explicitly disabled, and inference network egress is independently blocked.
Private manifest example:

```json
{"opaque_case":{"opaque_series":{"path":"relative/volume.nii.gz","modality":"MR","sequence":"T2 axial"}}}
```

```sh
curl http://127.0.0.1:18093/health
curl -H "Authorization: Bearer $MRI_TOKEN" -H 'Content-Type: application/json' -d '{"case_id":"opaque_case","sequence_id":"opaque_series","task":"total_mr"}' http://127.0.0.1:18093/jobs
curl -H "Authorization: Bearer $MRI_TOKEN" http://127.0.0.1:18093/jobs/JOB_ID
```

GET /jobs/JOB_ID/artifacts/NAME serves only allowlisted successful job artifacts with authentication.
Evidence IDs mri:JOB_ID:NAME refer to this endpoint; JSON never contains full voxel arrays.

## Build and checks

Dockerfile requires an explicitly selected CUDA base. Actual DGX runtime: ARM64 GB10,
CUDA 13, PyTorch 2.11.0+cu130, Python 3.12.13; base image ID
71944f077d9807b57e8b0c0591baf78712420c081dbbaf2f9ac7f99c96f049d0.
Server GitHub access failed: copied verified full official Git repository, then installed the
same commit through local git+file URL in Dockerfile.offline-source. A shallow copy failed.
Preserve existing proxies for model download; never mount hospital images during download/build.
The default Dockerfile's GitHub path still requires build-time connectivity.

Install requirements plus pytest/httpx in an isolated environment, then:

```sh
PYTHONPATH=src python -m pytest -q tests/mri_segmentation tests/test_agent.py tests/test_image_search_tools.py
```

Synthetic tests cover geometry, units, empty masks, components, path containment, cache keys,
failed-cache exclusion, request/auth bounds and AMA binding. Existing tests validate framework
and retrieval compatibility. Real GPU runs are engineering checks, without manual-label comparison.
No Dice, lesion sensitivity or clinical accuracy is reported.

## Running service and AMA integration (2026-11-03)

The DGX service is now running as `cwb-totalsegmentator-mri-service` with a fixed
TCP ingress `cwb-totalsegmentator-mri-ingress` on **127.0.0.1:18093**. The internal
inference network has no external route (tested: TCP connect returns ENETUNREACH).
Rootless internal-network publishing was inaccessible, so the lightweight relay
joins both bridge and internal networks and forwards only to the fixed service.
It does not accept arbitrary destinations. Inference retains read-only NAS/weights,
24-GiB memory limit, four CPUs, single GPU job and read-only container root.
The ingress uses 128 MiB and 0.5 CPU. Both containers restart unless stopped.

Current controlled scope is ONE demo case/sequence, not the entire hospital dataset.
The source is an existing hospital MRI manifest; public dataset status has NOT been
verified. Do not label it public or redistribute it. No clinical accuracy is claimed.

All four required MRI bundles (850/851/852/589) must be installed before startup.
The inference subprocess now uses a fixed Python entry point with thread and GPU
allocation limits. Startup verifies all required checkpoints and fingerprints weights.
API token is read from MRI_TOKEN_FILE, never printed or committed.

Deployment files are `start_service.sh`, `stop_service.sh` and `loopback_proxy.py`.
`MRI_DEPLOY_DIR` points to the dedicated directory with config/token (mode 600),
config/manifest.json, weights/, outputs/, and examples/mri_segmentation/.
Startup creates new containers and intentionally fails on name conflicts; to resume
existing stopped containers use `docker start` with these two exact names.
Stop only these two containers using `stop_service.sh`.
Do not start a second inference service against the same outputs/GPU.

AMA mirrors retrieval integration: episode-bound `make_tools` -> explicit Tool schema
-> ToolResult text/images/evidence_ids -> Agent evidence releases and existing Recorder.
No runner, agent, recorder or retrieval collection change was needed. Unlike retrieval's
synchronous search, segmentation uses submit then bounded status polling. Only IDs
from the operator-controlled episode mapping may be submitted; only jobs submitted
by that plugin instance may be polled. Preview downloads are authenticated, bounded,
hash-checked and attached through ToolResult.images. No proxy or redirect forwards tokens.
Model-facing arguments contain IDs/task only; private paths/token stay operator-side.

For local AMA, establish an SSH tunnel to DGX port 18093, then set:

```sh
export MRI_SERVICE_URL=http://127.0.0.1:18093
export MRI_TOKEN_FILE=/private/operator/path/token
export MRI_EPISODE_MAP=/private/operator/path/episodes.json
export MRI_PREVIEW_DIR=/private/operator/path/previews
```

`episodes.json` is an explicit trusted mapping, e.g.:

```json
{"episode-id":{"case_id":"opaque_case","sequence_ids":["opaque_series"]}}
```

Pass `--tools /absolute/path/examples/mri_segmentation/ama_tools.py` to the existing
AMA run/chat command for that episode. This plugin also works alongside the existing
retrieval mode because it uses unique tool names. Configuration does not authorize
sending hospital images to an external LLM: use an approved local model for real data.

Reproduce the API/AMA test without contacting any language model:

```sh
PYTHONPATH=src:. python examples/mri_segmentation/verify_ama.py --episode-id episode-id --sequence-id opaque_series --output-dir /private/operator/path/live-check
```

This uses the actual AMA Agent/Tool loader with a deterministic tool-call driver,
real HTTP and actual DGX GPU inference. The completed organ and lesion tasks both
released four evidence references and attached previews into Agent history.
Organ prediction: 1092.2370 mL. Lesion prediction: 100.7562 mL, six 26-connected
components (NOT six confirmed lesions). Both returned review_required. Small organ
volume differences between repeated inference are possible; cache reuse is exact for
a completed protocol/key, inference itself is not claimed bitwise deterministic.
The live check produced local private history/summary files, not committed artifacts.
Regression: 138 tests passed (MRI service, AMA agent, retrieval tools).
This validates the call/evidence path, not autonomous clinical reasoning or accuracy.

CT is supported upstream through different tasks/weights. This service deliberately
accepts MR only; CT requests must not be relabeled MR. CT support needs its own
controlled manifest, HU/input validation, pinned CT task protocol, weights and tests.
