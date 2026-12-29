# Post-hoc evaluation

`ama eval` reads a saved `ama run`. It does not restart the agent or replay tools.
For a local example with no patient records or model services, run the
[synthetic CDM demo](../datasets/mimic_cdm_demo/README.md).

## Pick a dimension

```bash
ama eval "$RUN" --dimension answer
ama eval "$RUN" --dimension grounding
ama eval "$RUN" --dimension confidence
ama eval "$RUN" --dimension all
```

For a dimension-based `eval.json`, omitting `--dimension` means `all`. This selects
only enabled entries. Naming a dimension explicitly selects it alone. Answer,
Grounding and Confidence each have their own registered `BaseEvaluation` subclass.
Confidence is reserved for future algorithms; requesting an unimplemented dimension
writes `not_implemented`, produces no rows for that dimension and returns a nonzero
exit code. In a combined assessment, completed dimensions are still saved.

```json
{
  "answer": {"enabled": true, "judge_model": "dgx-qwen36-judge"},
  "grounding": {"enabled": false, "judge_model": "dgx-qwen36-judge", "structured_output": true},
  "confidence": {"enabled": false}
}
```

`--eval-config FILE` replaces the evaluation settings for one invocation.
`--config FILE` selects the model registry, defaulting to `ama.json`.
MIMIC-CDM OpenQA and regression use `dgx-qwen36-judge` from [ama.json](../ama.json)
with the [Qwen3.6 non-thinking sampling settings](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8#best-practices)
and temperature 0.7. The agent uses its own `dgx-qwen36` settings.
Set `answer.judge_model` to `dgx-medval-4b` to run the same rubric with MedVAL-4B.
The same registry includes `qwen3.8-flash`, `deepseek-v4.1-flash` and `qwen4-max`
through DashScope. These three aliases require `DASHSCOPE_API_KEY`.
Choose the agent with `ama run --model` and the judge with `answer.judge_model`.

A classification-only dataset needs just `{"answer":{"enabled":true}}`.
Existing datasets with `{"scorer":...}` keep their original `ama eval RUN`,
`--scorer` and `RUN/metrics.json` behavior.

## Select one evaluator per question

Each line of `targets.jsonl` describes one episode. The keys in `turns` are
the original dataset observation IDs. A single episode can mix both answer modes.

```json
{"id":"example","turns":{"t1":{"answer":"yes","evaluator":"classification","labels":["yes","no"]},"t2":{"answer":"appendicitis","evaluator":"open_qa"}}}
```

Only Answer opens the reference file. It validates every selected target before
invoking a judge. Each submitted `Decision.answer` is a string.

- **Classification** compares the whole answer against a fixed vocabulary. Unicode
  case folding and whitespace normalization apply to labels, references and
  predictions. An unknown label scores zero and lowers `valid_answer_rate`.
  A wrong label within the vocabulary scores zero and counts as valid.
- **OpenQA** grades the submitted primary diagnosis against the reference, even
  when the two strings match. The judge receives the question, reference and a
  candidate containing `diagnosis` (the submitted `answer`) and `reasoning_summary`.
  The summary helps clarify the diagnosis. It can be empty. The judge leaves
  evidence verification to Grounding. History, tool outputs, citations and images
  stay out of the grading request.

## Grading prompts and the Answer rubric

[grading_prompts.yaml](../src/ama/evaluation/grading_prompts.yaml) contains the
complete instructions. Answer uses `diagnosis` for OpenQA, Grounding uses
`grounding` for trajectory evidence verification, and `confidence` is reserved
for Confidence. Classification needs no prompt or judge. The dimension chooses
its prompt key. Omit `task`. The optional `judge_prompt` field accepts only `rubric`.

| Verdict | Meaning | Score |
| --- | --- | ---: |
| `correct` | Correct and sufficiently complete primary diagnosis | 1 |
| `partial` | Correct core diagnosis with missing or imprecise important details | 0.5 |
| `incorrect` | Wrong primary diagnosis or direct contradiction | 0 |

The Answer judge returns a JSON verdict and reason. The evaluator computes `score`
using the weights above. `strict_accuracy` counts only `correct` and uses the
same denominator. For example, 77 correct, 8 partial and 15 incorrect give
a mean of 0.81 and a strict accuracy of 0.77.

To compare judges, save the following as `medval.json` outside the dataset.

```json
{"answer": {"enabled": true, "judge_model": "dgx-medval-4b"}}
```

```bash
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600 --eval-config medval.json
```

Check the generation settings in both snapshots. The registry entries have
different defaults. Use `--config` to control sampling for a paired comparison.
Compare `metadata.request_sha256` per observation to verify identical messages.

## Grounding protocols

The default `received_atomic_v0` evaluates the submission against received evidence.
For independent verification of exact reasoning spans against cited lines, see
[the cited target protocol](cited-target.md). Select `cited_target_v1` with
structured output enabled. Report the two protocols separately.

## Grounding v0

`received_atomic_v0` assesses the evidence for observations and clinical inferences.
Use `ama eval "$RUN" --dimension grounding` when the dataset configuration
names a Grounding judge. To work without the dataset mount, save the dimension
configuration above outside the dataset and pass `--eval-config`. To keep a
shared run read-only, use the second command with a separate private destination.

```bash
ama eval "$RUN" --dimension grounding --eval-config "$CFG" --timeout 600
PYTHONPATH=src python scripts/eval_grounding.py --run-dir "$RUN" --out-dir "$PRIVATE" \
    --judge-model dgx-qwen36-judge --timeout 600 --concurrency 3 --structured-output
```

Repeat `--episode-id` to restrict the batch, or set `--limit` to take its first
N episodes in manifest order. Workers have separate judge instances. The main
thread writes results in manifest order. The selection, resolved prompt, model
settings and protocol version are saved with the assessment.

### Constrained first-pass output

On the tested DGX Qwen3.6 Chat Completions endpoint, set
`grounding.structured_output` to `true` in the evaluation config or pass
`--structured-output` to the batch script. The default uses unconstrained text
generation for compatibility with other backends. The endpoint must support strict JSON Schema,
including positional array schemas and alternatives. No automatic downgrade
or second request is made.

The generated schema fixes the number and order of sentence IDs. Each entry
contains either one or more atomic facts with reasons and source arrays, or
an empty list with a required explanation. The format never supplies the
clinical verdict. The same semantic prompt, parser and scoring rules apply
to both modes. Compare `request_sha256` to verify identical messages,
`format_sha256` to verify the response format, and `judge_parse_rate` to
measure valid first responses. Source validity and skipped facts are separate
diagnostics.

### What the judge sees

Grounding uses one text request per nonempty submitted decision with readable history. The evaluator numbers the `reasoning_summary`
sentences. The splitter uses English punctuation and common abbreviations. A single request contains
the submitted decision, numbered statements and user and tool messages from
`messages_before(turn_index)`. Tool messages carry the recorded tool name,
arguments when present and released IDs from `evidence_before`. System messages,
assistant prose, future results, reference labels and citation validity stay out
of the judge input. The evaluator never loads targets or calls the tools.

The judge evaluates each premise and each clinical inference separately, including
comparative likelihood, diagnoses, causes, rule-outs and recommendations.
Use the final answer as context even when it repeats the reasoning. Only the
answer unit has a `comparison` followed by `answer_status`. Compare it with
the earlier conclusions before deciding if it adds any medical information. For `novel`, score only added, conflicting
or stronger assertions. A bare restatement of the favored diagnosis adds no
certainty. For `duplicate` or `non_medical`, require an empty facts array and
a reason. Assess reasoning first, including the diagnostic conclusion.
A reasoning unit can have no claims only with `skip_reason="non_medical"`.
Only a duplicate answer carries `duplicate_of`, a nonempty list of earlier
reasoning unit IDs. Each linked unit must contain an assessed claim. The
parser rejects missing links and links to skipped units even if other sentences
have claims. An answer without reasoning has no duplicate option. The judge
must assess any new conclusion, even when its premises were already scored.
The parser checks the links, while the judge determines semantic equivalence.
An answer without reasoning can still carry new medical claims. Support depends on the strength
of the claim and the clinical link to observed findings. The judge explains
that link using its own medical knowledge. No guideline retrieval runs here.

Missing agent citations do not lower the score. A visible catalog supplies
names and availability only.

| Atomic verdict | Meaning | Scored |
| --- | --- | --- |
| S / `supported` | The observations support the claim at its stated strength | 1 |
| U / `unsupported` | The reason identifies missing support | 0 |
| C / `contradicted` | A finding or an applicable criterion explicitly conflicts with the claim | 0 |
| `image_only` | A delivered image is needed to verify the fact | Excluded |

The judge returns `units` in input order with the original integer `id` and
a `facts` array. Each fact contains `claim`, `claim_type`, `reason`, `verdict`,
`evidence_refs` and `exam_ids`. Empty reasoning units require `skip_reason`. For skipped answers, the evaluator
uses the comparison as the skip reason. Message IDs (M1, M2, ...) are local to a decision. In strict
mode the schema limits `evidence_refs` to those messages and `exam_ids` to
IDs released by tool results. A bundled examination can support multiple
claims. Each reason should name the specific finding, value or wording.
The judge must not invent separate IDs for parts of a bundled examination.
Unreleased exam IDs are reported in `unresolved_exam_ids` and do not link to
an examination or change the verdict. For unconstrained output, a message
reference may also use an original evidence ID.
It resolves only when it names a unique source message.
Unresolved IDs remain in `unresolved_refs`. S and C keep their verdict and
weight if no source resolves. Inspect `missing_evidence_ref` and the separate
rates for S and C. A resolved ID alone does not validate the medical claim.

### Measures and failures

* Decision `score` is S / (S + U + C) over scored facts. Each row also records
  `metadata.trajectory_score` using pooled counts for the same run and episode.
  Aggregate `score` averages evaluable trajectories equally. `fact_precision`
  pools all scored facts. A longer answer can carry more weight in that ratio.
* `claim_type` separates patient observations and direct derivations
  (`factual`) from medical relationships, conclusions and recommendations
  (`inferential`). Keep each premise separate from the inference it supports.
  `factual_support_rate` and `inferential_support_rate` each use S / (S + U + C)
  within that type, or null for an empty denominator. Summary rates pool
  the raw counts in `factual_counts` and `inferential_counts`. Both include
  a separate `image_only` count. `duplicate_answers` counts skipped repeats.
  The text judge sees delivery metadata but cannot inspect pixels.
* A sentence passes when all its scored facts are S. A C takes priority over U
  for display. Sentences with no scored facts are excluded from
  `sentence_pass_rate`. The compatibility metric `fact_density` uses fully
  supported units over all parsed units. Sentence counts include the final
  answer unit when present. A duplicate answer with no new claims is skipped.
* `trajectory_pass_rate` counts evaluable episodes with no U or C. `coverage`
  divides evaluable episodes by all selected episodes. Episodes with zero
  scored facts get a null score and never count as a pass. See `skip_counts`
  for no submission, empty response, no facts and image-only decisions.
* A transport error, unusable history, malformed JSON, missing sentence,
  invalid fact or missing skip reason leaves the decision unscored. A failed
  decision makes its episode unscored and the run `incomplete`. Valid decisions
  remain in the fact and sentence statistics. The CLI saves the assessment and
  exits nonzero. Grounding does not retry the request or repair a verdict.
  Check `input_sentences`, `judge_error_counts`, `failed_decisions` and the
  matching row metadata. A deliberate skip alone does not fail the run.

### Evidence and examination tables

The same writer exports two JSONL tables for either entry point. Join within
`run_id`, `episode_id`, `observation_id` and `turn_index`. A fact's `exam_ids`
and an exam's `fact_ids` connect them. A message can contain an entire panel,
so a message reference alone does not assign every analyte to the fact.

* `facts.jsonl` retains the unit kind (`reasoning` or `answer`), numbered
  statement, atomic claim, verdict, reason, source locations, missing-ID flag
  and exam states. `metadata.sources` gives
  the original message index, image count when present and tool binding.
  Each `ImageRef` in `image_refs` identifies the original message and part
  by zero-based index. A tool attachment is linked only through its explicit
  call marker. `SpecialistReader` defines an optional future adapter. This
  evaluator never opens images or sends pixels. Reserve `image_only` for
  findings and dependent conclusions that need a delivered image. Score
  independently verifiable text as usual.
* `exams.jsonl` records catalog entries, requests and results, including items
  absent from the answer. `received` means a result was delivered.
  `available_not_received` means a visible listing without a result.
  `not_available` records an explicit empty result in this environment.
  `unknown` is used for unresolved requests or absent mappings. Neither a
  missing result nor an unopened report implies a negative finding.
  `literal`, `judge_link` and `not_detected` describe observable mentions.
  None proves actual use, necessity or the cause of a diagnostic mistake.

For new importers, preserve user and tool text, call IDs, decision boundaries
and evidence releases in standard AMA traces. Claim scoring is independent
of the importer. Structured catalogs in `list_*` results can expose `reports`,
`examinations`, `tests` or `images` with IDs and names. Laboratory rows can
supply `results[].evidence_id` and `label`. Other tools retain the available
message-level provenance. Extend the catalog adapter for additional schemas
before claiming complete exam coverage. No hidden environment inventory is
read. These tables support later evidence interventions without performing them.

### Offline checks

`python -m pytest tests/evaluation/grounding` runs the data-free contracts.
Set `AMA_GROUNDING_REPLAY` to an authorized replay directory to run the full
checks. Set `TMPDIR` inside that directory to keep temporary results private.
The replay suite uses the recorded paired MIMIC-CDM and AgentClinic selection.
It expects `cohort.json` keyed by group with run path, run ID, episode IDs and
file digests, archived Answer assessments in those runs and one
`requests/<sha256>.json` per decision containing `request_sha256`,
`format_sha256`, `episode_id`, `response_metadata.finish_reason` and judge
`content` from a strict run. The key hashes the exact UTF-8 message array serialized by Python
with `ensure_ascii=False, sort_keys=True`. Missing recordings fail the checks.
There is no live inference fallback. Keep the archive outside version control.

## Read an assessment

Each invocation gets a new `RUN/evaluations/<evaluation_id>/` directory.

| File | Contents |
| --- | --- |
| `config.json` | Resolved dimension settings and `judges.<dimension>` with prompt key, full grading prompt, SHA-256, model settings and score mapping |
| `results.jsonl` | `EvaluationResult` rows with episode, observation, optional call index, dimension, evaluator, score, metrics and metadata |
| `facts.jsonl`, `exams.jsonl` | Grounding only. Atomic facts and examination history |
| `metrics.json` | Run and evaluation IDs, dimension status, separate aggregates per evaluator and the existing output protocol checks for Answer |

For Answer, every expected question remains in the report. Missing, malformed, blank and
unexecuted answers score zero. A judge transport failure or an invalid response
after one parsing retry leaves `score` null. Such cases lower coverage and make
the assessment `incomplete` with a nonzero exit code. Inspect `judge_errors` and
`judge_parse_rate` alongside the mean. Rates include `num`, `den` and `value`,
with null values for empty denominators. The CLI reports aggregates only.
Keep all assessment files, especially judge explanations, with the restricted run.
For judged Answer rows, `metadata.native_verdict` stores the returned category.
Use `ama.evaluation.score_verdict(native_verdict, policy)` to apply an alternate
mapping to saved verdicts offline. The policy maps the three verdicts to scores.

## How a trajectory is reconstructed

```python
from ama.trajectory import TrajectoryReader

for episode in TrajectoryReader(run_dir):
    for call in episode.turns:
        print(call.turn_index, call.observation_id, call.tool_call_ids)
```

The reader uses `manifest.json`, `messages.json`, `decisions.jsonl` and
`diagnostics.jsonl`. One trajectory represents an episode. An observation is
a dataset input. One `TurnTrace` represents one model call, which can request
multiple tools. `turn_index` is zero-based within the episode, and
`message_index` refers to its assistant reply or the insertion point for a
failed request. Decisions remain bound to dataset observation IDs. The last
call that submitted a decision supplies the answer row's turn index.

The parent record defines episode order and selected attempts for parallel and
recovery runs. Older records without call diagnostics use assistant messages in
the recorded message ranges. Missing histories are flagged in `metadata`.
The three dimensions receive the same trajectories through
`BaseEvaluation.evaluate(trajectory)`. New implementations live in
`ama.evaluation.answer`, `ama.evaluation.grounding` and `ama.evaluation.confidence`.

`messages_before(turn_index)` returns the prefix available to a model call.
`evidence_before(turn_index)` maps released IDs to message indices, using
observation ranges and tool call IDs. `resolve_citations(observation_id)`
restricts that map to the submitted citations at the decision. A repeated ID
can have multiple source messages. Missing bindings return an empty list.
These methods locate source messages without opening targets or invoking tools.
Confidence can select `online` or `post_hoc` in configuration. Online belief
measurements will require instrumentation in a future runner. The reader
preserves events and makes no inference about unrecorded beliefs.

## Matched MIMIC-CDM runs

The canonical NAS path is `processed/ama_benchmark/mimic_cdm/`. Both tasks
contain the same 2,400 admissions in the same order. Pairing is the default
protocol. It requires no extra flag or intermediate conversion.

```text
processed/ama_benchmark/mimic_cdm/
├── benchmark.json
├── classification/    # fixed-label accuracy
└── open_qa/           # free-text diagnosis, LLM judge
```

Each task has its own `instructions.txt`, `targets.jsonl` and `eval.json`.
Both expose the same history, tools and lab mapping. Only Classification
shows the candidate diseases. The prompt digest in each target prevents
using one task's references to grade a run of the other task.

Classification uses the four labels in `pathology_ids.json`. OpenQA derives
`answer` from the first primary entry in `discharge_diagnosis.csv` in
[MIMIC-CDM v1.1](https://physionet.org/content/mimic-iv-ext-cdm/1.1/).
The importer removes headings and list markers, stops at secondary sections
and joins likely line wraps. The hidden target also stores `source_reference`
(the original discharge entry), `coarse` (the label and vocabulary) and
`review_flags`. Only the extracted primary text goes to the judge. No discharge
fields are added to histories, tool data or regression inputs.

Extraction is heuristic. Multiple clauses, unclear boundaries, uncertain wording
and pathology mismatches require review. Flagged entries stay in the denominator.
Check `references_for_review` and per-row `reference_review_flags` before
attributing discrepancies to the judge. `coarse_label_accuracy` measures a
single matching label mention in the diagnosis, allowing modifiers and rejecting
multiple labels and common preceding negations. This lexical check cannot
resolve synonyms or all negations.

Both `dataset.json` files declare the same ordered splits.

| Run option | Admissions | Selection |
| --- | ---: | --- |
| `--split sample` | 100 | 25 per diagnosis, seed 42, shared with OpenQA regression |
| `--split all` | 2,400 | Every admission in the full import |

The importer draws the sample once and records the ordered IDs in
`benchmark.json`. Runs follow the order in `dataset.json`. Omitting `--split`
runs every episode in the directory.

Set `NAS_DATA_ROOT` to the mounted data root and `RUNS` to restricted storage.
Use the existing directories directly. To build a **new** copy from authorized
MIMIC-IV-Ext-CDM v1.1 CSVs, run the following once.

```bash
RAW="$NAS_DATA_ROOT/raw/mimic-iv-ext-clinical-decision-making"
CDM="$NAS_DATA_ROOT/processed/ama_benchmark/mimic_cdm"
ama import mimic-cdm --source "$RAW" --out "$CDM"
```

The importer refuses to overwrite an existing directory. A standalone export
with `--per-class 25 --seed 42` has the same 100 IDs in `all` and `sample`.
Smaller fixtures and custom subsets expose only `all`.

Run the OpenQA sample and use the path printed by `ama run` as `OPEN_QA_RUN`.

```bash
ama run "$CDM/open_qa" --model dgx-qwen36 \
  --tools src/ama/importers/mimic_cdm_tools.py --split sample \
  --max-calls 24 --concurrency 4 --timeout 600 --runs-root "$RUNS/open_qa"
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600
```

Run Classification on the same sample in a separate runs directory.

```bash
ama run "$CDM/classification" --model dgx-qwen36 \
  --tools src/ama/importers/mimic_cdm_tools.py --split sample \
  --max-calls 24 --concurrency 4 --timeout 600 --runs-root "$RUNS/classification"
ama eval "$CLASSIFICATION_RUN" --dimension answer
```

Report Classification accuracy and the OpenQA rubric mean separately.

### OpenQA regression

The `mimic-cdm` sample uses `open_qa/` and the semantic rubric. Regression preparation reads
`open_qa/dataset.json` → `splits.sample` directly and checks the ordered IDs
against `benchmark.json`. A missing, duplicated or reordered sample fails
preparation. It also checks class balance, prompt binding, target type and
tool coverage. The input lock preserves the order. Only these 100 cases enter
the tool database. The input projection contains no references.

```bash
# Prepare once for a new NAS root. Supply the reviewed digest of benchmark.json.
ama regression prepare --benchmark mimic-cdm --suite sample --nas-root "$NAS_DATA_ROOT" \
  --source "$CDM/open_qa" --source-lock "$CDM/benchmark.json" \
  --source-lock-sha256 "$REVIEWED_BENCHMARK_SHA256"
ama regression check --benchmark mimic-cdm --suite sample --nas-root "$NAS_DATA_ROOT" \
  --execution-config benchmarks/regression.execution.example.json
```

The primary-reference version `open-qa-primary-100-seed42-v2` uses
`processed/ama-evaluation/mimic-cdm/open_qa/sample/`. The example checks
inputs without model calls. Execution also requires a pinned release and
[tool registration](regression/remote-tools.zh-CN.md) built against these locks.
The previous `open-qa-100-seed42-v1` used coarse references. Compare the
versions on identical saved decisions and keep their scores separate.
After inference the trusted operator sends the question, primary reference,
submitted diagnosis and reasoning summary to the internal judge. The offline
scoring container verifies the request digests and replays the matching replies.
The reported
`open_qa_score` is the rubric mean. Judge failures make the assessment incomplete.
Regression pins `dgx-qwen36-judge`. The grading YAML contributes to the scorer identity,
so changing the prompt starts a new comparison baseline without changing the cohort.

**Deprecated** — `processed/mimic-iv-ext-clinical-decision-making/` and its
`mimic_cdm_paired/`, `mimic_cdm_interactive/` and `mimic_cdm_full_info/`
directories remain for historical records. The prior three-view scorer and
its regression inputs are retired. Old runs and sample files stay in place.

Use only services approved for the data. Check the workspace's retention,
training and human review settings against
[PhysioNet's guidance for MIMIC](https://www.physionet.org/news/post/llm-responsible-use/).
The [synthetic demo](../datasets/mimic_cdm_demo/README.md) shows how to
use a DashScope agent and the internal judge with the same registry.
