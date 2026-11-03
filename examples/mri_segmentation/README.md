# MRI segmentation prototype (not deployment validated)

Independent AMA plugin + asynchronous service. Base: retrieval PR #21 head
`d8dd081`. No shared framework, retrieval collection, MedGemma or server changes.

## Evidence and scope

Source inspected: [TotalSegmentator c59be95](https://github.com/wasserth/TotalSegmentator/tree/c59be95b839252dd993e1e32ff3369168d9f4eab), declaring 2.18.0.
This exact Git revision is required at startup, not a presumed equivalent PyPI release.
README lists total_mr and liver_lesions_mr under Apache-2.0 freely available tasks.
`map_tasks_config.py`: total_mr default models 850/851, 1.5 mm resampling;
liver_lesions_mr model 589, robust automatic liver crop, no fast mode.
Weights are from v2.5.0-weights; the runtime fingerprints all installed model files.
Do not modify the read-only model bundle while running. Weights have NOT been downloaded or inference-tested here.

[Organ paper](https://arxiv.org/abs/2405.19492v2) describes sequence-independent MRI segmentation.
[Lesion paper](https://doi.org/10.1007/s10278-025-01716-y) reports imperfect lesion detection and overlap;
these published results are not validation of this wrapper or hospital data.
Sequence-specific training applicability still requires review before clinical experiments.
DWI, T2 and contrast phases must retain actual sequence labels; equal performance is not promised.
Only operator-curated MR NIfTI gzip inputs, explicit 3D, mm units, finite voxels and valid geometry.
NIfTI alone cannot prove modality: the trusted manifest provides it.
No diagnostic HCC/ICC classification, manual ROI, cross-sequence propagation or vector indexing.

## Architecture and data flow

`ama_tools.make_tools` binds an operator-owned episode to permitted sequence IDs.
Submit returns a job ID; status returns bounded measurements and evidence IDs.
Bearer-authenticated `POST /jobs` validates the manifest entry and root containment.
A queue of two pending jobs feeds one GPU worker. `core.load` bounds voxel allocation;
`core.measure` requires matching shape/affine/spacing and binary masks before measurement.
Volume is foreground count times absolute affine determinant in mm³, divided by 1000 for mL.
The target explicitly distinguishes liver from liver_lesions. Components use 26-connectivity,
no size filtering; only the largest 20 component volumes are returned. Components are not true lesions.
All nonempty results require review; empty masks are distinct from failures and do not exclude lesions.
Full PNG and 10-mm-margin crop PNG/3D crop are selected from the prediction, never manual ROI.
The preview uses native voxel axes, with affine/orientation interpretation required; it is not a clinical viewer.

Worker snapshots the source on local SSD, hashes that snapshot, and removes it after processing.
Successful cache keys include input hash, model bundle hash, sequence, task and processing protocol.
Cache reuse verifies artifact hashes; failures never write successful entries.
Mask, geometry, protocol, source hash and model hash are preserved with provenance.
`GET /jobs/{job}/artifacts/{name}` requires the same token and an allowlisted successful artifact.
Evidence IDs `mri:<job>:<name>` resolve through that endpoint; no raw 3D arrays enter tool JSON.
One service token is one trust domain, not multi-tenant authorization.

## Local engineering tests

Install requirements into an isolated Python environment plus pytest/httpx, then:

```sh
PYTHONPATH=src python -m pytest -q tests/mri_segmentation
```

Tests use synthetic NIfTI and fake inference/HTTP; no external model API or hospital data.
No Dice or clinical accuracy is reported. Server architecture, CUDA, rootless Docker,
weights and real organ/lesion inference remain unverified because SSH key authentication failed.

## Configuration and API

Keep manifests, tokens, weights and outputs outside Git. Example private manifest:

```json
{"opaque_case":{"opaque_series":{"path":"relative/volume.nii.gz","modality":"MR","sequence":"T2 axial"}}}
```

Set MRI_INPUT_ROOT (read-only NAS mount), MRI_OUTPUT_ROOT (own SSD), MRI_MANIFEST,
MRI_TOKEN (at least 32 characters), TOTALSEG_WEIGHTS_PATH (read-only predownloaded weights).
Startup checks the installed Git revision, hashes weights and disables upstream usage statistics.
Preserve host proxies for controlled model download; runtime must have no outbound internet.
Do not mount hospital data during image build or model download.

```sh
uvicorn examples.mri_segmentation.service:from_env --factory --host 127.0.0.1 --port 8093 --workers 1 --no-access-log
curl -H "Authorization: Bearer $MRI_TOKEN" -H 'Content-Type: application/json' -d '{"case_id":"opaque_case","sequence_id":"opaque_series","task":"total_mr"}' http://127.0.0.1:8093/jobs
curl -H "Authorization: Bearer $MRI_TOKEN" http://127.0.0.1:8093/jobs/JOB_ID
```

For AMA, set MRI_SERVICE_URL, MRI_TOKEN, MRI_EPISODE_MAP (episode -> case_id and
sequence_ids), and load `examples/mri_segmentation/ama_tools.py` using the existing tools option.
Plugin instances only permit polling jobs they submitted; their scope is not restored after restart.

## Deployment gate and failure modes

Dockerfile is a build template, NOT a validated DGX image. Choose an actually tested ARM64
CUDA/PyTorch base digest; verify CUDA capability and rootless NVIDIA CDI first. Use a dedicated
container name, non-root UID, read-only root filesystem, tmpfs /tmp, read-only NAS and weights,
SSD output mount, memory/CPU limits, one GPU, and host binding `127.0.0.1:8093:8093`.
Use an internal Docker network to prevent egress while allowing localhost published access;
check this on the actual rootless host. Do not deploy until resource sharing with MedGemma is coordinated.
POST bodies are bounded to 4096 bytes before JSON parsing.

Timeout is 3600 seconds. Errors expose stage + stable code, not exception text or patient paths.
Jobs are in memory (maximum 1000); restart loses polling state but keeps verified disk cache.
Stop only this foreground process/container. In-flight jobs must be resubmitted after restart;
partial directories are never cache hits. Operator cleanup/retention and graceful worker shutdown
are not implemented. Do not run multiple workers or replicas against one output directory.

Remaining acceptance gates: stronger per-task model-bundle completeness checks,
durable jobs/graceful shutdown, container build/egress checks,
actual DGX resource check, two real task runs and local overlay review. Trusted aligned annotations,
if available, must be evaluated separately without entering inference preprocessing.

## DGX single-case engineering run (2026-11-03)

A one-off isolated container successfully ran `total_mr`, `roi_subset=['liver']`,
on one original T1_PV volume selected from the existing controlled MRI manifest.
No manual ROI was read. Input: 512×512×76, approximately 0.8203×0.8203×3 mm.
Output shape/affine/spacing passed checks. Predicted liver volume: 1092.2048 mL.
Inference plus measurement: 18.236 seconds (excludes startup and model hashing).
PyTorch peak allocated CUDA memory: 2,620,505,600 bytes; this is NOT total process
or container peak memory. Container exited 0, OOMKilled=false; limit was 24 GiB.
Network disabled during inference; NAS/model mounts read-only. No images or masks
are committed. This does not validate segmentation accuracy or the asynchronous
HTTP/AMA production deployment. Lesion inference remains untested.

Actual runtime: ARM64 GB10, CUDA 13, PyTorch 2.11.0+cu130, Python 3.12.13.
Base image ID: 71944f077d9807b57e8b0c0591baf78712420c081dbbaf2f9ac7f99c96f049d0.
GitHub access failed inside build; copied the verified full official Git repository
and installed the same commit through a local git+file URL. A shallow copy failed;
full history fixed installation. The default MRI task checks weights 850 AND 851,
even with liver-only output, and uses 852 for automatic cropping. All three were
predownloaded through the existing host proxy. Any standalone Python-API runner
must protect its entry point with `if __name__ == '__main__'` for multiprocessing.
Earlier statements about SSH and container validation describe the initial draft;
this run supersedes those specific blockers, not remaining acceptance gates.
