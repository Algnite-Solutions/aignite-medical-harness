# MedFrameQA dataset card and reproduction

MedFrameQA is an English, single-turn multi-image multiple-choice task. One source
question becomes one AMA episode/turn. All non-null image_1…image_5 fields retain
slot order and frame_N evidence IDs. Questions and option text are preserved;
options receive positional A–Z labels as needed. Decision v3 answer is exactly one uppercase
label; the runner supplies the common citations/reasoning_summary envelope and binds
turn_id. The exact task instructions live in `src/ama/importers/medframeqa.py`.

The [three-case real-data demo](../datasets/medframeqa_demo/README.md) exercises
`ama chat`, `ama run` and `ama eval` with ten original images from the pinned
release. Its source attribution and image digests accompany the dataset.

Sources checked on 2026-11-04:

- [Paper v2](https://arxiv.org/html/2505.16964v2): multi-image clinical reasoning,
  educational video frames; 2,851 questions, 2–5 frames per question. Published model
  results are not predictions for AMA runs.
- [HF card](https://huggingface.co/datasets/SuhaoYu1020/MedFrameQA/blob/main/README.md):
  CC BY 4.0, test only, six embedded-image Parquet files. Includes question_id,
  question, options, correct_answer, reasoning_chain, image URLs, video and clinical
  metadata. Preserve attribution and review underlying video/image rights before
  redistributing assets. The three-case demo includes a small attributed subset.
- [Original code](https://github.com/haojinw0027/MedFrameQA/tree/e83fbe3b97a3297beebc997108469bd73b535d0d):
  evaluation adds option labels in original order; answer parsing includes heuristics.
- [AutoMedBench staging](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff7/eval_vqa/stage_hf_datasets.py):
  task medframeqa-task, test, default 500, sorted random.Random(42).sample row indices;
  retains question/option order, converts frames to JPEG quality 92, skips no-image rows,
  uppercases reference labels. It loads HF without revision. Dataset collection main
  checked at 5394fe7aa73e6b5891fe43942c99f4b0c2b50873.

AMA preserves original supported JPEG/PNG/WebP bytes rather than re-encoding frames.
It migrates QA semantics and label accuracy, not the five-stage agent research workflow,
search tooling, permissive parsing or official leaderboard score. The historical
staged source revision and exact selected IDs are unverified; a current 500-row sample
cannot establish equivalence. Real snapshot acquisition and byte validation were completed during the onboarding200
experiment below. NAS publication is documented in the dated section at the end. The catalog still declares both suites unavailable
and default regression is disabled. Only CDM/CXR remain enabled.

## Clean environment and data preparation

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev,medframeqa]'
export NAS_DATA_ROOT=/your/authorized/nas/root
export MEDFRAMEQA_RAW="$NAS_DATA_ROOT/source/medframeqa/REVISION"
export MEDFRAMEQA_AMA="$NAS_DATA_ROOT/converted/medframeqa/REVISION"
```

First reuse an authorized existing snapshot. Otherwise resolve and record a full HF
commit SHA, obtain the six Parquet files listed in that revision's data card using
your existing approved download method, and place them under MEDFRAMEQA_RAW. No
credentials are required by the importer. Create snapshot_manifest.json there:

```json
{"repository":"SuhaoYu1020/MedFrameQA","resolved_revision":"FULL_40_HEX_SHA",
 "files":[{"path":"data/MedFrameQA_full_with_images_part1.parquet","sha256":"FILE_SHA256"}]}
```

Include **every** downloaded shard, with actual SHA-256 digests. This manifest is a
local integrity record, not independent proof that files match HF. Verify revision
and file digests against the upstream snapshot before reviewing a cohort. Import
accepts partial snapshots for offline development; it never calls a partial snapshot
the official full dataset. Path-only images are rejected; use embedded image bytes.

```sh
ama import medframeqa --source "$MEDFRAMEQA_RAW" --out "$MEDFRAMEQA_AMA"
bash scripts/run_medframeqa.sh freeze --source "$MEDFRAMEQA_AMA" --suite sample \
  --out "$NAS_DATA_ROOT/medframeqa-sample.lock.json"
ama regression prepare --benchmark medframeqa --suite sample \
  --source "$MEDFRAMEQA_AMA" --source-lock "$NAS_DATA_ROOT/medframeqa-sample.lock.json" \
  --nas-root "$NAS_DATA_ROOT"
ama regression list --nas-root "$NAS_DATA_ROOT" --benchmark medframeqa
```

Freezing sorts unique episode IDs (SHA-256 of raw question_id UTF-8); sample takes
first 100, no randomness, full takes all imported test IDs. Candidate pool, ordered
selection, source revision/files, metadata and image digests are bound by the cohort
lock. Fewer than 100 candidates cannot form sample. Review and retain this private
lock; prepare consumes it and validates digests, never resamples. full means the
entire **specified snapshot test pool**, only equivalent to original 2,851 test when
all six official shards and identities are verified. Freeze/prepare full separately
with `--suite full`; never rename sample. Existing outputs are never overwritten.

Prepare writes only small projections under
`processed/ama-evaluation/medframeqa/{sample,full}` with inputs/, evaluation/,
manifest.json and final prepared.json. It references converted images and targets
on NAS; no tools directory. Conversion stores content-addressed image bytes once per
hash in its own artifact store. Keep the source dataset private: it contains targets
and provenance. Inference uses only the existing restricted input/image projection;
never mount raw snapshots, provenance, evaluation locks or targets for inference.

## Verification, inference and scoring

```sh
RUN_API_TESTS=0 python -m pytest -q
python -m pytest -q tests/integration/test_dataset_contract.py -k medframeqa
ama regression check --config /your/site.json --execution-config /your/execution.json \
  --benchmark medframeqa --suite sample --nas-root "$NAS_DATA_ROOT"
```

The lifecycle test uses 100 explicitly synthetic colored-frame questions, frozen
selection, prepare, check, fake model run and the actual standard eval entrypoint.
No provider or NAS is contacted. For actual inference, follow
[regression execution](regression/execution.zh-CN.md): explicitly configure the
prepared scope, a vision-capable model, execution file and budget before enabling
this benchmark. Real runs require an explicitly authorized model configuration and budget; CI stays disabled.
`ama run --help`, `ama eval --help`, and `ama regression run --help` describe the
standard generation and score-only interfaces. check verifies inputs/readiness;
it neither generates predictions nor establishes answer accuracy. eval consumes
saved Decisions and evaluator targets, with histories supported.

Exact uppercase labels determine accuracy. Missing/invalid answers and duplicate
submissions for a turn count zero without leaving the denominator. Text answers,
substring guesses and lowercase labels are invalid. Valid-answer rate and strict
output compliance (runtime output_validation.strict_compliance) are separate metrics;
missing diagnostics are not strict compliance. A missing/invalid reference raises
an evaluation failure. The scorer is in `src/ama/medframeqa_score.py`, covered by scorer_identity;
answer_accuracy is registered for generic reporting. New task registration does not
enable real regression.

Failures: missing/corrupt images, duplicate/missing IDs, empty questions, duplicate/
invalid options, invalid references or checksum/path violations abort import and
remove temporary output. No records are silently skipped; successful reports record
n_imported and n_skipped=0. Source-lock drift and mismatched selection abort prepare.
Byte-preserving import cannot detect answer text already burned into source pixels;
source content review remains necessary before interpreting experiments.


2026-11-04 real snapshot verification (`96083ae9405b2fdb687005c65902f2ee3d7c9f12`): all six shard LFS SHA-256 hashes matched; 2,851 unique IDs. Option counts: 5:76, 6:2724, 7:48, 8:2, 9:1; 43 references are F. AutoMedBench config A–E does not cover the actual release. AMA retains all options and accepts exactly one of each question’s labels; no option truncation or exclusion of F-reference questions. This corrects the earlier configuration-only assumption.

## Onboarding200 experiment (2026-11-04)

A separately named 200-question cohort is now prepared locally from all 2,851 test
questions at revision `96083ae9405b2fdb687005c65902f2ee3d7c9f12`. Files were downloaded
from hf-mirror.com and each byte SHA-256 matched its revision-tree LFS oid. Mirror
metadata matching is an integrity check, not independent verification of a historical
AutoMedBench snapshot. No rows were skipped during real import.

`bash scripts/run_medframeqa.sh prepare --source CONVERTED --root NEW_ROOT`
selects the first 200 ascending SHA256(question_id) IDs, saves the complete ordered
candidate pool and source identity, and builds a named standalone subset. Images are
hardlinked on the same filesystem; preparation needs that filesystem capability.
The existing generic freeze/prepare lifecycle treats this explicitly named subset
as its full pool. This local full scope has 200 questions and **does not represent**
the original full test or the catalog's standard sample100. It does not alter global
catalog availability or enable regression CI. Source/outputs are private and immutable
for the experiment; ROOT must be within authorized local storage and ignored by Git.

The selected cohort has 675 distinct image files: 76 two-frame questions, 42 three,
10 four, 72 five. Options: 193 six-option, 3 five-option, 4 seven-option. Reference
labels include two F answers. Cohort lock SHA256:
`8b2ec0a2ccd0667b856009e76237095eb5ca0314a7e95b2b501c7731bd5c26ee`.

## Unified prepare, run, recover and report

All onboarding preparation, inference, native-run assembly and reporting live in
`scripts/medframeqa.py`; only transport recovery remains in
`scripts/medframeqa_recovery.py`. Use the retained shell wrapper with `PYTHON_BIN`
set to your environment's Python. The former onboarding/results/batch module
entry points have been removed.

```sh
export PYTHON_BIN="$PWD/.venv/bin/python"
export EXPERIMENT_ROOT=/your/private/new-onboarding200
bash scripts/run_medframeqa.sh prepare --source "$MEDFRAMEQA_AMA" \
  --root "$EXPERIMENT_ROOT" --count 200
bash scripts/run_medframeqa.sh run --root "$EXPERIMENT_ROOT" \
  --config /your/private/models.json --env-file /your/private/model.env \
  --model YOUR_ALIAS --pilot
# Inspect the pilot, then reuse it in the complete run:
bash scripts/run_medframeqa.sh run --root "$EXPERIMENT_ROOT" \
  --config /your/private/models.json --env-file /your/private/model.env --model YOUR_ALIAS
# Only if authorized: retry no-response transport failures, never returned answers.
bash scripts/run_medframeqa.sh recover --root "$EXPERIMENT_ROOT" \
  --config /your/private/models.json --env-file /your/private/model.env \
  --model YOUR_ALIAS --max-attempts 3
bash scripts/run_medframeqa.sh report --root "$EXPERIMENT_ROOT" \
  --out /your/private/new-results-snapshot.json
# Standard score-only entry point for a saved merged run:
ama eval "$EXPERIMENT_ROOT/runs/YOUR_ALIAS/complete-summary/merged"
```

Run/recover now execute model aliases serially in the foreground. Ctrl+C saves the
native interrupted run and batch status, exits 130, and starts no further cases or
models. Interrupted requests require inspection; they are never automatically replayed.
This cannot cancel work already accepted by a remote provider. Ordinary failed
transport requests stop `run`; explicit `recover` applies a separately saved bounded
policy, respects Retry-After and stops on authentication/quota errors. Invalid or
incomplete returned outputs remain final. Pilot responses are reused. Unknown
in-flight or unrecorded requests block resumption.

Before inference, `trusted_inputs` hashes only public source files against the
frozen cohort, reconstructs the expected prepare projection and checks its input
lock, file hashes, episode order and image allowlist. `verify_runtime` binds actual
runtime bytes to that projection. No targets, eval rules or private provenance are
opened by this preflight. Native runtime directories retain only public inputs and
images, including after inference. `merge_batch` assembles a separate standard run
whose evaluator manifest points to the source dataset; only then does standard eval
read references. `snapshot` verifies saved initial messages against the trusted
frozen source rather than deriving expectations from the mutable runtime.
Changing prepared and runtime together, or editing their input lock, is rejected
while the cohort/source trust anchor remains fixed. Locks are integrity records,
not signatures against an attacker replacing the entire source and trust anchor.

New batches bind both Chat Completions and Responses transport code, the runner,
recorder, schema, unified experiment and recovery implementation, plus scorer
identity. Historical experiment locks and outputs remain unchanged; use archived
code to resume an old experiment. Changed implementations/configurations require a
new experiment root. Saved old runs remain available for read-only reporting.
Responses configurations use `api=responses`, `max_output_tokens` and optionally
`service_tier=default` or `flex`; these are distinct inference configurations.

## Measured results

The original four runs finished on November 5; two supplements finished on November
10. Every run covers the same frozen 200 questions. Qwen has one no-response API
failure after six attempts, retained as zero in the denominator. Coverage does not
mean that every question received a model answer.

| Model | Temperature | Correct / 200 | Accuracy | Valid answer rate | Strict output compliance | Final API failures |
|---|---:|---:|---:|---:|---:|---:|
| GLM-5.3-Flash | 0 | 120 | 60.0% | 191/200 (95.5%) | 163/200 (81.5%) | 0 |
| Qwen3.8-Flash | 0 | 119 | 59.5% | 196/200 (98.0%) | 197/200 (98.5%) | 1 |
| DeepSeek | 0 | 113 | 56.5% | 189/200 (94.5%) | 193/200 (96.5%) | 0 |
| DGX Qwen3.6 | 0 | 30 | 15.0% | 54/200 (27.0%) | 28/200 (14.0%) | 0 |
| DGX Qwen3.6 | 1 | 40 | 20.0% | 78/200 (39.0%) | 32/200 (16.0%) | 0 |
| GPT-6.1 Sol | 1 | 121 | 60.5% | 192/200 (96.0%) | 200/200 (100.0%) | 0 |

Strict compliance concerns the Decision envelope, while valid-answer rate requires
a label allowed by this question. A compliant null answer can be invalid for task
accuracy. GLM and Qwen differ by one question; these descriptive scores establish
neither a reliable ranking nor causal differences in medical reasoning.

Historical settings: GLM uses its existing Coding endpoint with no explicit token
cap; Qwen and DeepSeek use max_tokens8192; DGX uses max_tokens2048 and
`chat_template_kwargs.enable_thinking=false`. All four used temperature0, timeout180s,
one model call per attempt, serial cases with 1s pacing, historically parallel
models. The DGX temperature1 supplement retained the same client settings otherwise.
Sol uses Chat Completions with temperature1, reasoning_effort=medium,
max_completion_tokens4096 and store=false. Models and budgets differ; these are not
controlled model comparisons. Teacher/service descriptions identify DGX as
Qwen3.6-35B-A3B, but the weight revision/digest was not independently verified.

| Original run | API attempts | Extra attempts | Retried questions | API failures across attempts | Exhausted questions |
|---|---:|---:|---:|---:|---:|
| GLM | 206 | 6 | 6 | 6 | 0 |
| Qwen | 224 | 24 | 15 | 25 | 1 |
| DeepSeek | 200 | 0 | 0 | 0 | 0 |
| DGX | 200 | 0 | 0 | 0 | 0 |

The 830 original cohort attempts exclude separate connectivity/diagnostic probes.
Recovery was subsequently authorized for no-response transient failures, at most
six cumulative attempts per case with bounded backoff and provider Retry-After.
All attempts and returned answers were retained. The supplements each made 200
calls without transport failures or retries. A timeout does not prove that a
provider incurred no cost. GLM's replacement key returned HTTP200 and resumed the
multi-image request, but the original logs lack DNS/TLS/queue timings: neither an
invalid old key nor a precise timeout root cause is established.

## DGX failure analysis

The original DGX run had 146 invalid Decisions: 134 normal stops and 12 length
limits. Of those, 127 contained exactly one standalone answer field with a valid
label; 65 such fields matched the reference. This is diagnostic text inspection,
not an alternative score. Formal accuracy remains 30/200. The observed failure is
primarily output-protocol compatibility; it does not measure medical competence
at 15%, or isolate model strength from prompt/template/service behavior.

All 678 image references (675 files) preserved order and data-URL bytes. Two
synthetic two-image service probes correctly described and swapped simple shapes.
This checks sender bytes/order and simple visual use, not medical detail quality
or the entire server image pipeline. The service reported vLLM
0.19.2rc1.dev134+gfe9c3d6c5 and context32768; original prompt/total maxima were
1956/3839 tokens, without evidence of context overflow. Requests explicitly disabled
thinking and returned no reasoning-field characters, although final content could
still contain lengthy analysis. The [official model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B#instruct-or-non-thinking-mode)
documents this switch; it does not verify deployed weights or template revision.

A separate six-case diagnostic selected the earliest two invalid/stop, two
invalid/length and two completed cases by terminal type, not answer correctness:
positions 1,2,43,47,3,4. Each condition used the same original inputs and one call
per case, temperature0/max_tokens2048, no retries.

| Diagnostic condition | Parsed Decisions | Strict compliance | Length stops |
|---|---:|---:|---:|
| Original prompt repeated | 2/6 | 0/6 | 1/6 |
| Prompt plus complete JSON example | 5/6 | 5/6 | 1/6 |
| Server JSON Schema constraint | 5/6 | 5/6 | 1/6 |

These selected cases cannot estimate improvement on the whole cohort. Format
success still included wrong choices; case43 differed between interventions.
A separately recorded maxLength512 summary constraint made case47 close its JSON
in 152 output tokens, but truncated its explanation mid-word. It is not a validated
fix. The 21 diagnostic requests (two shape probes, 18 comparisons, one amendment)
never replaced official outputs; original run bytes remained unchanged. The
[vLLM structured-output interface](https://docs.vllm.ai/en/latest/features/structured_outputs/)
was used directly for diagnostics; AMA's generic Model does not expose response_format.

The temperature1 DGX run improved by 10 correct cases (+27 newly correct, -17 lost),
but 121 replies still failed Decision parsing (113 stop, 8 length). Runs on different
dates do not establish an unchanged server identity or a temperature-only causal
benefit. Sol's eight invalid options were compliant null abstentions. Next work
should control prompt/template/model and output budget, measuring medical choices,
format and explanation completeness separately, without relaxing the main scorer.

## Audit, research scope and remaining requirements

Read-only audits checked all six saved runs against the same ordered cohort,
one t1 per case, actual initial prompts, option/image order and image hashes.
The original 830 attempts had no orphan attempts or duplicate returned answers.
Independent standard AMA eval of copied scoring projections matched native metrics;
original locks, manifests, predictions, messages and diagnostics were unchanged.
Private evidence stays under local_data/medframeqa: final-audit, final-results-snapshot,
pr-main-compatibility-snapshot, dgx-diagnostic-20261105 and supplement-20261110.
No per-case predictions or raw logs are committed. The small attributed real demo
is deliberately separate from private experiment artifacts.

[Paper v2 Table2](https://arxiv.org/html/2505.16964v2) reports Qwen2.5-VL-72B-Instruct
42.65%, GPT-4o45.67%, and MedGemma-27b-it45.47% on its full protocol. These differ
in models, cases, decoding and parsing from AMA; a reproduction ratio is **N/A**.
Current scores must not be divided by those paper values or attributed solely to
AMA's capabilities.

| Teacher requirement | Assessment |
|---|---|
| Real data/task migration and measured baselines | Implemented and audited; disclose Qwen's retained API failure |
| Matched/similar-model reproduction | Paper context supplied; matched-model, matched-case upstream-vs-AMA control remains missing |
| Diagnosis relevance | Includes clinical/image reasoning, also observation/localization/description |
| Tools and multi-turn diagnosis | Weak fit: all frames supplied together, one choice, no history-taking, tool choice or action feedback |
| AMA capability-gap attribution | Output compatibility observed; model/template/prompt/framework causes remain unseparated |
| Skip pathology | Metadata mainly CT/MRI/US/X-ray; 132 other records not individually screened, frozen cohort not changed retrospectively |

This completes a task-level 200-case baseline, while reproduction and causal
capability-gap requirements remain partly unmet. Treat MedFrameQA as an auxiliary
multi-image regression task, behind diagnosis tasks with tools and multiple turns.
Do not manufacture turns or tools to improve apparent relevance. A future paired
study should hold model and questions fixed and compare upstream and AMA protocols.
It was not started as part of this review fix. Real-model CI stays disabled.

## NAS publication and offline verification

On November16 the converted full2851 dataset was published under
`/mnt/nas/data/processed/MedFrameQA/medframeqa-test2851-96083ae/`.
Shared sample100/full2851 projections reside in
`/mnt/nas/data/processed/ama-evaluation/medframeqa/{sample,full}/`;
the named onboarding200 remains separate under
`/mnt/nas/data/processed/MedFrameQA/onboarding200-v1/`.
All 9,179 transferred files passed remote SHA-256 verification and relative resource
bindings were checked. Remote AMA runtime preflight still needs its Python
dependencies. NAS files do not imply catalog activation or a successful remote run.

Offline review tests cover public-only preflight, joint prepared/runtime/lock
mutation, frozen-source message checks, actual subprocess SIGINT, pilot/resume,
standard evaluation, and both Responses tiers with transport failure/quota/incomplete
outputs. The common lifecycle uses synthetic fixtures; the committed demo uses
three real cases. Install research extra as well for the full current main suite:
`python -m pip install -e '.[dev,research,medframeqa]'`.

November19 review validation: **998 passed, 11 skipped**, with real API tests
disabled. Read-only audit of six saved 200-case runs reproduced all standard eval
metrics and verified 9,063 original files unchanged. New private audit records are
`review-20261119-snapshot.json` and `review-20261119-audit-v2/audit.json` under the
original onboarding root. No model calls were made for this review fix.
