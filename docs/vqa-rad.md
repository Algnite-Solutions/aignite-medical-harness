# VQA-RAD: AMA import and fixed-subset comparisons

## 数据位置 / Prepared data

全量数据和固定100条验收包已由维护者上传到实验室 NAS：
`/mnt/nas/data/processed/VQA-rad`。这是内部存储位置，需要相应的 NAS 挂载和访问权限。

| Package | Episodes | Images | Split |
|---|---:|---:|---|
| Full / 全量 | 2,244 | 314 | train 1,793; test 451 |
| Fixed test100 / 固定子集 | 100 | 84 | test only; 55 yes/no, 45 open |
| Fixed test200 / 补充实验子集 | 200 | 135 | test only; 109 yes/no, 91 open |

NAS 上分别以包含 `dataset.json` 的目录作为 AMA 数据集路径；若子集有外层归档目录，
应指向其中的 `dataset/`。两包均含图像、问题、evaluator-only 答案、评分配置、双语数据卡、
来源记录和校验清单。无需重新下载或导入即可运行。仓库包含三条真实 demo；全量数据、运行记录和密钥保存在仓库外。

本地 test200 独立包：`data/processed/vqa-rad-test200-seed42-v1/dataset/`。
原全量和 test100 包保留。

## Task fit and reference baseline / 任务定位与来源对照

VQA-RAD tests whether a model can answer a focused question from a radiology image.
In AMA it provides an image-reading step that can support a diagnostic agent. Each
record is one turn; tool selection and multi-turn diagnostic decisions require a
separate experiment.

[Lau et al., Scientific Data 2018](https://doi.org/10.1038/sdata.2018.251)
report **60.6% closed-ended accuracy and 25.4% open-ended accuracy** for MCB_RAD
(Tables 2–3). This model was trained on VQA-RAD; the paper manually assessed
free-form questions and allowed semantic matches and partial credit. Its closed
category also includes limited-choice answers beyond yes/no.

| Condition | Paper reference | AMA test200 |
|---|---|---|
| Model / training | MCB_RAD, trained on VQA-RAD | General-purpose models, no fine-tuning in this experiment |
| Population | 300 free-form test questions, Tables 2–3 | Fixed 200 of 451 HF test QA records |
| Input | Image and question | Same input types, plus AMA Decision instructions |
| Categories | Open / closed, including limited choices | Open / yes-no, by the official staging rule |
| Metric | Manual accuracy, including semantic and partial credit | Normalized EM, token F1 and heuristic |
| Reproduction ratio | N/A | Different model, population and scoring protocol |

On the same subset, the offline always-`yes` baseline scores **0.275 overall**
(55/200) and **50.5% on yes/no questions** (55/109); open-question EM is zero.
Content scores and format compliance are reported separately below. The format
diagnostics identify interface failures; a paired native-versus-AMA experiment
is needed to measure the framework's effect on model capability.

## Source and migrated semantics

HF source: [`flaviagiammarino/vqa-rad`](https://huggingface.co/datasets/flaviagiammarino/vqa-rad/blob/bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9/README.md),
revision `bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9` (dataset card: CC0-1.0).

Official task code: AutoMedBench `eval_vqa` at
`5a19ff72491df7f8c0279438fcfade9364f9a8b7`:

| Evidence | Semantics retained |
|---|---|
| [Task config](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff72491df7f8c0279438fcfade9364f9a8b7/eval_vqa/tasks/vqa-rad-task/config.yaml) | Image + question, open and yes/no VQA. |
| [HF staging](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff72491df7f8c0279438fcfade9364f9a8b7/eval_vqa/stage_hf_datasets.py) | Defaults to all test rows, without a pinned HF revision. Limited staging selects sorted `random.Random(seed).sample` positions. Strips answers; raw stripped/lowercase `yes` or `no` defines `closed_yes_no`, otherwise `open`. |
| [Normalizer](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff72491df7f8c0279438fcfade9364f9a8b7/eval_vqa/answer_normalizer.py), [metrics](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff72491df7f8c0279438fcfade9364f9a8b7/eval_vqa/answer_metrics.py), [scorer](https://github.com/AutoMedBench/AutoMedBench/blob/5a19ff72491df7f8c0279438fcfade9364f9a8b7/eval_vqa/vqa_scorer.py) | Deterministic normalization, EM, token F1 and heuristic combination; missing/invalid answers score zero. |

The adapted scoring code retains the task branch's [license notice](licenses/AutoMedBench-LICENSE.txt):
non-commercial research only. The dataset's CC0 declaration is distinct from the code license.

## Architecture, data flow and failure modes

```text
Pinned local HF snapshot + source-manifest.json
  -> ama import vqa-rad
  -> dataset.json + episodes.jsonl + artifacts/ -> AMA execute -> saved decisions
  -> targets.jsonl + eval.json ----------------> AMA eval
```

- `src/ama/importers/vqa_rad.py`: `_snapshot` checks pinned version, source paths,
  both splits, file sizes and hashes. `import_vqa_rad` reads Parquet batches,
  emits one episode/turn per QA, deduplicates images, generates cards/audit files,
  validates and publishes a new directory. Existing outputs are refused; failed
  staging does not publish a partial package.
  The same module defines the AutoMedBench answer normalization and final
  heuristic, including its protocol-specific exact match and token F1.
  For separate semantic evaluation, `ama eval RUN --scorer open_qa --judge-model MODEL`
  reads `answer.text`. It uses `classification` for Yes/No questions and reports
  `keyword_match` and `llm_judge` on open questions. Save the original
  `metrics.json` first if you need both reports. The fixed comparison uses
  the default AutoMedBench-derived report.
- `scripts/verify_vqa_rad.py`: independently checks questions, answers, source
  row IDs/order, splits, decoded pixels and checksums; oracle/empty checks test
  scoring plumbing, not model performance.
- `scripts/vqa_rad_benchmark.py`: freezes test selection and input/evaluator hashes,
  uses native `execute()` and eval, with transport-independent retry/recovery/merge helpers in `scripts/vqa_rad_batch.py`.
  One persisted shard per QA; bounded transport retries, frozen returned answers,
  crash recovery, per-model lock, and mismatch rejection before resumption.
  The fixed comparison script explicitly retains output contract v2; normal AMA
  runs use the current default. The unified catalog registers VQA-RAD without
  enabling private regression until its sample/full bundles are prepared.
- `scripts/vqa_rad_benchmark.py export`: exports that exact frozen selection without
  resampling. Copies referenced images and unchanged episode/target/provenance
  records, writes a portable receipt and checksums, validates before publication.

Visible input contains only image and question. The task answer is
`{"text": "short English answer"}` inside AMA's Decision envelope. Reference answers
and answer-derived question types remain evaluator-only. The run loader does not
open targets/provenance; this application boundary is not a filesystem sandbox.
Do not give evaluated agents tools that expose evaluator files.

Unknown/duplicate decision IDs or turns and malformed references fail evaluation;
missing/invalid predictions stay in the denominator.

## Scoring and differences from AutoMedBench

Scorer: `vqa_rad_automedbench_v1`; metrics use 0–1 rates with numerator/denominator.

1. Lowercase, delete ASCII punctuation, collapse whitespace and strip.
2. Map whole-answer yes/no synonyms; otherwise normalize number words and
   standalone medical abbreviations using the explicit maps in the scorer.
3. Compute normalized exact match (EM) and multiset token F1. For normalized
   yes/no gold, heuristic = EM; otherwise heuristic = `(EM + F1) / 2`.
4. Macro-average over all expected questions, including failures as zero.

`TRUE!` matches `yes`; `yes, a lesion` does not. No article removal, stemming,
substring credit or semantic medical judge is added. Raw-answer question-type
counts and normalized yes/no scoring groups can differ.

Differences: AMA preserves train and test, uses stable split/source-row IDs,
keeps question type private, and saves metadata-free PNG instead of JPEG quality92.
AMA requires a single-string `text` answer object and completed-turn status.
We migrate the deterministic heuristic, not the optional LLM judge, Docker or
S1–S5 autonomous research workflow. Source train/test share 202 original image
hashes; QA-level test scores are not independent-image/patient estimates.

## Import, validation and export

The repository includes a [three-example real VQA-RAD demo](../datasets/vqa_rad_demo/DATASET_CARD.md)
([中文数据卡](../datasets/vqa_rad_demo/DATASET_CARD.zh-CN.md)). It contains the first
three records of the frozen test200 subset, with two yes/no questions and one open
question. Images and answers are included, so it runs directly after checkout.
Use a model alias configured in your local `ama.json`:

```bash
ama run datasets/vqa_rad_demo --split test --model YOUR_MODEL_ALIAS --max-calls 1 --timeout 180
ama eval runs/YOUR_RUN_DIRECTORY
```

Python >=3.11; `pip install -e '.[dev,vqa-rad]'`. Prepared NAS packages need no import.
For rebuilding, use the existing pinned local snapshot with its archived
`source-manifest.json` and `snapshot/` files. The initial downloader is retained in
local preparation records, outside this PR. A fresh HF download alone does not
supply the manifest required by the importer.

```bash
ama import vqa-rad --source /path/to/pinned-snapshot --out /path/to/new-full
PYTHONPATH=src python scripts/verify_vqa_rad.py \
  --source /path/to/pinned-snapshot --dataset /path/to/new-full
PYTHONPATH=src python -m pytest -q -m 'not api'
```

Full ordering: train then test, lexicographic shard order, physical Parquet row order.
Full package checksums use SHA256 of the sorted file/hash JSON map, compact
separators `(',', ':')`, excluding `checksums.json`. Runtime/card/name changes can
change whole-package hashes. Explicit source indices and hashes are recorded.

The test100 selection is `sorted(random.Random(42).sample(range(451), 100))`.
It is our fixed comparison subset, not an official designated 100-case cohort.

```bash
export PYTHONPATH=src
bash scripts/run_vqa_rad.sh prepare --dataset /path/to/full \
  --benchmark /path/to/new-cohort --count 100 --seed 42
bash scripts/run_vqa_rad.sh export --cohort /path/to/new-cohort \
  --out /path/to/new-test100/dataset
```

The standalone subset uses relative artifacts and needs no parent dataset.
`source_cohort.json` retains selection positions/IDs/hashes and the original cohort
hash but omits the machine path. Its checksums file states its aggregate algorithm.
The historical `cohort.json` and model runs retain their original paths/hashes;
copying them does not relocate a resumable historical experiment.

## Actual test100 results / 实测结果

Executed 2026-10-21, same frozen 100 QA inputs for all three PR #12 configurations:

| Alias | Request model | API | Max output tokens |
|---|---|---|---:|
| `glm-5.3-flash` | `glm-5.3-flash` | Zhipu Coding `/api/coding/paas/v4` | Unspecified |
| `qwen3.8-flash` | `qwen3.8-flash` | DashScope compatible | 8192 |
| `deepseek-v4.1-flash-1017` | `deepseek-flash` | DeepSeek | 8192 |

Temperature 0, timeout180s, one call per episode, one-second delay, at most three
transport attempts. Provider thinking defaults retained. These settings match the
saved #12 manifests. GLM has no explicit output cap; API model aliases are provider-managed.

| Model | Valid answers | Heuristic | EM | Token F1 | Yes/no | Strict AMA | Reported tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| GLM | 97/100 | 0.6601 | 0.62 | 0.7002 | 48/55 | 93% | 163,286 |
| Qwen | 99/100 | 0.6713 | 0.63 | 0.7126 | 49/55 | 100% | 211,193 |
| DeepSeek | 100/100 | 0.5712 | 0.53 | 0.6125 | 42/55 | 100% | 162,157 |

GLM: three outputs lacked envelope `answer`; four additional answer-only outputs
were recovered but not strict. Qwen: one strict `answer=null` abstention. Failures
and abstention score zero among all 100. Transport retry events: 0/3/1 respectively;
returned outputs were never regenerated, and pilot outputs were reused.
Strict compliance measures output format separately from answer correctness.

To run a configured model, supply a local configuration and credentials:

```bash
bash scripts/run_vqa_rad.sh run --benchmark /path/to/cohort \
  --runs-root /path/to/runs --config /path/to/models.json --env-file /path/to/.env \
  --model glm-5.3-flash --model qwen3.8-flash \
  --model deepseek-v4.1-flash-1017 --workers 3
```

The same command with `--max-new-cases 1` runs a reusable pilot. Saved output can
be evaluated offline using the `compare` subcommand with the same cohort, run root and aliases.
Comparison checks frozen selection, config/code hashes, actual initial messages,
image hashes, terminal coverage and all-case denominators before writing results.

## Actual test200 results / 200 条补充实验

The three API configurations above ran on 2026-11-01; DGX Qwen3.6 ran on
2026-11-04. All use the same selection:
`sorted(random.Random(42).sample(range(451), 200))`, from the same pinned source
and test ordering. These are 200 QA records, not 200 patients; 135 distinct images,
109 yes/no and 91 open questions. Source positions and checksums are saved with
the standalone package.

The selection includes all previous 100 records. All 200 were run afresh per model;
old outputs were not mixed into this experiment, and the test100 results are retained.

| Model | Temperature | Valid answers | Heuristic | Overall EM | Token F1 | Yes/no EM | Open EM | Strict AMA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM | 0 | 187/200 | 0.5748 | 54.0% | 0.6096 | 78.9% | 24.2% | 91.0% |
| Qwen3.8 | 0 | 199/200 | 0.6152 | 57.0% | 0.6603 | 83.5% | 25.3% | 100.0% |
| DeepSeek | 0 | 200/200 | 0.5641 | 52.5% | 0.6033 | 78.9% | 20.9% | 100.0% |
| Qwen3.6 (DGX) | 0 | 188/200 | 0.5788 | 54.5% | 0.6125 | 77.1% | 27.5% | 23.0% |
| Qwen3.6 (DGX) | 1 | 193/200 | 0.5925 | 56.5% | 0.6199 | 77.1% | 31.9% | 27.0% |
| GPT-6.1-Sol | 1 | 200/200 | 0.5531 | 49.5% | 0.6112 | 80.7% | 12.1% | 100.0% |

In the November 1 runs, GLM returned 13 invalid decisions and Qwen3.8 abstained
once. These score zero, with all 200 records retained in the denominator.
Transport retry events for those three runs were 6/8/0;
interrupted batches resumed only unfinished requests. Each episode has exactly
one saved returned output, including invalid outputs. Pilot outputs were reused.

The November 1 comparison checked identical inputs, cohort coverage and code
hashes; offline recomputation reproduced its report byte-for-byte. The package was exported
separately, and the nine benchmark/export tests passed.

- Standalone package aggregate SHA256: `938ae06b08e38f3fa7330a0afb830c8727094499b856671c3025d7dbe7b72c7c`.
- Comparison SHA256: `a0a50d4c4871217502225ba2d96a766e506adcaf71c11ea2e5747231052d8506`.
- Local records: `data/experiments/vqa-rad-pr12-test200-seed42-v1/` (ignored by Git).

## DGX Qwen3.6 / 本地服务实验

The DGX service exposes model alias `qwen3.6`; the operator identifies the deployment
as Qwen3.6-35B-A3B. The API does not expose a weights revision. Requests use
`temperature=0`, `max_tokens=8192`, timeout 180s and up to three transport attempts,
with provider thinking defaults. The frozen test200 cohort is reused.

The execution source is commit `ca8eb99`, using output contract v2. Its system
prompt adds main's clarification that `turn_id` identifies the dataset observation
(commit `c9ed762`). The images, questions and task instructions are unchanged.
The configuration, service metadata and executed code are archived alongside the
local run under `data/experiments/vqa-rad-dgx-qwen36-test200-seed42-v1/`.

All 200 cases completed evaluation: **188 valid answers**, one abstention, and
11 replies that exhausted the 8,192-token output budget without final text
(`finish_reason=length`). These 12 cases score zero. Seven transport retries were
recorded; returned answers were not regenerated.

Format diagnostics: 46 strict Decision envelopes, 131 embedded JSON Decisions,
and 12 answer-only objects. The existing AMA parser extracted these 189 Decisions
without another model call; strict compliance is **23%**, separate from the
**54.5% normalized EM**. No scorer or prompt was changed after inspecting outputs.

The actual user messages match all three earlier test200 runs. Offline
recomputation reproduced the original report hash, including its local paths:
`8f2e72db8037045fcc65fb4c1497ff0b89cb10f5a364db10c6f12ccd79315a67`.

Use the same benchmark command above with `--model qwen3.6-dgx` and a local model
configuration pointing to the DGX OpenAI-compatible endpoint, request model
`qwen3.6`, and the settings above. Configure `api_key_env` as `VQARAD_DGX_KEY` and
set `VQARAD_DGX_KEY=EMPTY` for this deployment.

## Temperature-1 supplement / 温度统一后的补测

Executed on 2026-11-10 with explicit `temperature=1`, the same 200 cases,
8,192 output-token cap and provider-default thinking. Initial image/question/system
messages match the earlier DGX run byte-for-byte. Qwen3.6 produced 193 valid answers,
six unparseable Decisions and one reply exhausted the output cap. GPT-6.1-Sol
produced 200 valid, strict Decisions. All cases remain in the denominator.

Qwen3.6 recorded nine bounded transport retries. Its interrupted request at
position 189 had no persisted response and was archived before resuming;
the first 188 saved answers were reused. GPT recorded no transport retries.
GPT used Chat Completions with `max_completion_tokens=8192`; its explicit
temperature-1 preflight returned HTTP 200. The current runner also supports
native Responses configurations such as `sol` and `sol-flex`.

Local records: `data/experiments/vqa-rad-test200-temp1-v1/`.
Comparison SHA256 values:

- Qwen3.6 temperature 1: `344c56fb728d22041d55e3935d8f32b743e8c3119fac84c598b9e50f66dbb0e0`.
- GPT-6.1-Sol temperature 1: `691dd97949d5ee3e156f92a0a3ae5944d2a712c206eb47c0d532630baf2e74e5`.

## Current commands and locks

`bash scripts/run_vqa_rad.sh --help` lists import, verify, prepare, run,
compare and export. Each command also accepts `--help`. Model aliases and API
selection come from the supplied configuration.

New cohorts use `vqa_rad_test_seeded_v2`, freezing `provenance.jsonl` with
targets and evaluator metadata. Execution verifies visible inputs only.
Batch code hashes include the Responses transport, VQA scorer and batch helpers.
The earlier flag-style benchmark invocation remains supported.

Historical v1 experiment locks and outputs retain their original bytes and hashes.
Replay those experiments using their archived source, available at commit
`3fa1191`. Prepare a new v2 cohort in a new directory for the current runner.
The six results above were recomputed before this refactor.

## Verification evidence

- Review update on 2026-11-17: **1,011 passed, 11 skipped**, including Responses
  default/flex retry, resume, incomplete-output and quota tests. The real three-case
  demo passed native CLI run/eval offline; the unified prepare/export commands
  also passed on real source data. Full source QA/pixel validation passed again.
- Offline suite after syncing SLAKE/main: **869 passed, 2 skipped** (optional upstream
  MedAgentBench checkout and Docker Compose). Includes synthetic import/scoring,
  answer isolation, frozen sampling, retry/resume and portable export tests.
- Real full conversion: all 2,244 source QA records/pixels checked; 314 artifacts.
  Full and test100 file hashes, native structure and target isolation passed.
- Actual 100-record package copied to a different directory and loaded successfully;
  original cohort bytes unchanged. No extra model API calls during export.
- Official-function comparison: 566 normalization inputs and 5,094 metric pairs
  matched within 1e-12. Saved model outputs reproduced comparison byte-for-byte.
- Full aggregate hash: `30b76770ceb830d2e9f54324083a5550d80f1662af0a0969240aef2e309093ac`.
- Original comparison SHA256: `ee123b31e986a62b653fd86786798d4a300276eb85b4bf50c19a3f769b18732f`.

Source locks, per-case provenance and model outputs remain outside Git. Comparison
hashes cover the original run records, including their local paths.
