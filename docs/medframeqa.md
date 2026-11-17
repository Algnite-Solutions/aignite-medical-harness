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
this benchmark. This migration authorizes no real-model run or CI expansion.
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

Example execution after reviewing private models.json and providing key environment
variables through an existing authorized env file:

```sh
bash scripts/run_medframeqa.sh run --root ROOT --config PRIVATE_MODELS.json \
  --env-file PRIVATE_ENV --model glm-5.3-flash --model qwen3.8-flash \
  --model deepseek-v4.1-flash-1017 --model dgx-qwen36 --pilot
# Inspect pilot outcomes, then run the same command without --pilot.
```

Each model uses the same 200 IDs and Decision v3 instructions. Three cloud settings
follow the existing VQA-RAD200 onboarding: temperature0, GLM coding endpoint with no
explicit token cap, Qwen/DeepSeek max_tokens8192. DGX follows existing dgx-qwen36:
max_tokens2048, enable_thinking=false. Request timeout180s, one call per question,
serial per model with 1s pacing, at most four models in parallel, no transport retries.
Different token caps/provider defaults limit causal comparisons. Endpoints/keys are
private configuration, not embedded in this script.

Pilot outputs are reused. Inference projections contain only prepared public files
and content-addressed images. Targets/eval enter only a temporary scoring stage and
are removed in finally. Native one-case runs are merged with the existing merge_batch
helper and evaluated by standard AMA eval. Missing/invalid outputs stay in denominators.
A saved or uncertain request is never silently regenerated. API failures stop that
model; a failed pilot requires inspection before continuation. The real DGX pilot
returned non-JSON text despite a successful response; inspection was recorded privately
and that output was retained as invalid, with no prompt change or repeat call.

The newly added offline test covers pilot reuse, zero repeated requests on resume,
reference isolation during inference, standard merged eval, and source-drift rejection.
Full offline verification after merging main@40dedea: 848 passed, 2 skipped (loopback tests require permission to
bind local sockets). Four-model coverage and score-only verification finished on 2026-11-05.
GLM/Qwen/DeepSeek/DGX accuracies are 60.0/59.5/56.5/15.0 percent; Qwen retains one exhausted API failure in the 200-question denominator. See the final results report for retry counts and limitations. Per-case outputs and
protocol/run records stay under ignored local_data/medframeqa, never in Git.


[四模型最终结果与老师要求的验收判断](medframeqa-onboarding-results.zh-CN.md)：已完成200题覆盖及离线评分复核，包含API失败、重试次数、论文参考值和适配分析。


## Unified experiment entry point and reviewed code identity

`bash scripts/run_medframeqa.sh --help` lists freeze, prepare, run, recover and
report. The `import` subcommand delegates to `ama import medframeqa`. Set
`PYTHON_BIN` to the Python executable in your environment. `prepare` exports a
named fixed subset and its locks. `run --pilot` runs its first case, and a later
`run` reuses that response. An explicit `recover` resumes a blocked run with the
saved timeout and model settings. Completed or invalid replies are final.

```sh
bash scripts/run_medframeqa.sh recover --root NEW_ROOT --config PRIVATE_MODELS.json \
  --env-file PRIVATE_ENV --model YOUR_ALIAS --max-attempts 3
bash scripts/run_medframeqa.sh report --root ROOT --out NEW_REPORT.json
```

New runs bind both Chat Completions and Responses transport code, the runner,
recorder, schema, native run assembler and recovery implementation. References,
provenance, public metadata and all selected images are hashed in cohort locks.
Historical source and experiment locks are preserved. Continue old experiments
only with their archived implementation. A changed implementation must use a new
experiment root, and saved historical runs can still be assessed without new calls.

The November 10 Chat Completions Sol run uses `temperature=1`,
`reasoning_effort=medium`, `max_completion_tokens=4096`, `store=false`. These
optional model fields are now supported by the standard transport. Explicit
Responses configurations use `api=responses`, `max_output_tokens` and optionally
`service_tier=default` or `flex`; they define a separate inference configuration.
The offline tests cover both tiers, timeout recovery, quota failures, incomplete
responses and resume. No provider call is needed for those tests.

On November 16, all 2,851 converted test questions were published under
`/mnt/nas/data/processed/MedFrameQA/medframeqa-test2851-96083ae/`. Prepared
sample100/full2851 projections are under
`/mnt/nas/data/processed/ama-evaluation/medframeqa/{sample,full}/`, with the named
onboarding200 root separate under `processed/MedFrameQA/onboarding200-v1`.
All 9,179 transferred files passed remote SHA-256 verification and relative
resource bindings were checked after publication. Remote AMA runtime validation
is pending its Python dependencies. Catalog enablement remains a separate decision.

See [all six measured runs](medframeqa-onboarding-results.zh-CN.md), including
DGX temperature 1 (20.0%) and GPT-6.1 Sol temperature 1 (60.5%).
