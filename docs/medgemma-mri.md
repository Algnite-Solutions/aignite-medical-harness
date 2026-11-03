# MedGemma MRI observation tool — experimental

Baseline: PR #21 head `d8dd081`, branch `cwb/image-search-integration`.
This addition does not modify AMA core or retrieval. Retrieval reports, labels,
answers and future-turn data are never assembled into the model prompt.

## Evidence and assumptions

Official sources:
- https://huggingface.co/google/medgemma-1.5-4b-it
- https://github.com/google-health/medgemma/blob/main/notebooks/high_dimensional_ct_hugging_face.ipynb

The official 3D example uses ordered images interleaved with slice numbers,
uniform sampling up to 85 CT slices, AutoProcessor and
AutoModelForImageTextToText with bfloat16. CT HU windows are NOT MRI windows.
Our MRI adaptation uses canonical RAS axial slices and volume-wide 1st/99th
percentile grayscale normalization. This is a design assumption requiring
clinical evaluation, not a validated official MRI preprocessing recipe.
Default 16 slices, maximum 32; endpoints included. Only sampled axial slices
are observed. Oblique acquisitions retain their affine; no resampling is done.
Positions are the RAS coordinates of voxel (0,0,index), not slice centers.

Local context policy is 32768 tokens including 512 generated tokens, additionally
bounded by model config. Excess input is rejected, not truncated. No retrieval
vectors are used as visual inputs. Generation max_time is cooperative, not a
hard CUDA interruption deadline; the concurrency lock remains held until return.

## Architecture and data flow

`medgemma_mri_tools.make_tools` binds dataset absolute path + episode ID to an
operator-approved case and sequences. Model arguments cannot choose a case or
server path. Binding files must contain only authorized single-turn episodes.
`Engine.read` resolves the case/sequence manifest, `prepare` checks containment,
SHA256, file size and voxel count, canonicalizes NIfTI and samples images.
`TransformersBackend.answer` forms one multimodal prompt and decodes only new
tokens. `Observation` separates execution/format validity from clinical correctness
(always not_evaluated). AMA receives bounded JSON text and a content-derived
observation evidence ID. Raw model prose is untrusted, not a reference answer.
No confidence probability is inferred.

## Configuration

Keep configuration and caches outside Git on local SSD. NAS and model mounts
are read-only. Manifest format:

```json
{"case001":{"T2":{"path":"case001/t2.nii.gz","sha256":"<64 hex characters>"}}}
```

Client binding format (trusted, prepared by an operator):

```json
{"/absolute/dataset":{"episode001":{"case_id":"case001","sequences":["T2"]}}}
```

Only NIfTI 3D volumes are supported; DICOM/4D and automatic series selection are
not supported. Maximum file size 256 MiB and 32 million voxels. Manifest integrity
and immutable read-only source files are operational requirements.

## Start and stop

First verify free unified memory, GPU activity, model snapshot integrity and its
40-character upstream revision. Do not stop existing services to make room.
Set MRI_MODEL_HOST, MRI_DATA_HOST, MRI_CONFIG_HOST, MRI_CACHE_HOST to dedicated
paths, and MRI_MODEL_REVISION to the verified snapshot commit. Config directory
contains manifest.json and api-key (random ASCII secret >=24 characters).

```sh
docker compose -p cwb-medgemma-mri -f deploy/medgemma-mri/compose.yaml build
docker compose -p cwb-medgemma-mri -f deploy/medgemma-mri/compose.yaml up -d
docker compose -p cwb-medgemma-mri -f deploy/medgemma-mri/compose.yaml down
```

Only the new container is managed. Host port 8771 is loopback-only. Image is an
ARM64/GB10 candidate requiring target validation; dependencies and image have not
been validated on DGX. One worker, one active inference, 24 GiB container memory
limit, offline model loading; no runtime downloads or external imaging APIs.
Clients use an SSH tunnel to port 8771. Set MRI_PORT, MRI_KEY_FILE and
MRI_EPISODE_BINDINGS locally and use `--tools src/ama/medgemma_mri_tools.py`.
To combine retrieval, export a separate make_tools factory concatenating each
adapter's bound tools; do not pass retrieval outputs to this service.

API: POST /read, X-API-Key authentication, application/json:

```json
{"case_id":"case001","sequence":"T2","question":"Describe visible abnormalities.","slices":16}
```

Client timeout 150 seconds; generation cooperative deadline 120 seconds.
401 authentication; 413 body >8192 bytes; 422 invalid request/volume/output;
429 busy; 503 inference failure. Errors omit server paths and exception text.
Bad digest, symlink escape, unsupported shape, constant/nonfinite intensities,
context overflow and oversized output fail closed. Client failure has no evidence ID.

## Verification status (2026-11-03)

DGX read-only inspection: ARM64, NVIDIA GB10, rootless Docker; 121 GiB RAM,
53 GiB available, 9.8 GiB swap used, GPU utilization 95% at inspection.
Existing model folder contains config and two safetensors shards; completeness
and revision not yet verified. No existing containers changed.

Real model inference, container build, resource peaks, clinical correctness and
real MRI end-to-end are NOT validated. GPU activity is high; no new model was
loaded. Synthetic tests use fake observations and do not establish reading quality.

Synthetic verification: 18 tests passed under Python 3.13 with a fake backend.
Run in an isolated environment with the service requirements plus pytest/httpx:
`PYTHONPATH=src python -m pytest tests/test_medgemma_mri.py -q`.
Core installs do not acquire inference dependencies; optional tests skip when
those dependencies are absent. The adapter still requires the core Pydantic schema.
