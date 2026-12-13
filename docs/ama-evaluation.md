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
only enabled entries. Naming a dimension explicitly selects it alone. Grounding
and Confidence each have their own registered `BaseEvaluation` subclass. Both
are reserved for future algorithms. Requesting either writes `not_implemented`,
produces no rows for that dimension and returns a nonzero exit code. In a combined
assessment, completed answers are still saved.

```json
{
  "answer": {"enabled": true, "judge_model": "dgx-qwen36", "judge_prompt": "rubric"},
  "grounding": {"enabled": false},
  "confidence": {"enabled": false}
}
```

`--eval-config FILE` replaces the evaluation settings for one invocation.
`--config FILE` selects the model registry, defaulting to `ama.json`.
The default [registry](../ama.json) includes two internal services. The CDM
`eval.json` uses `dgx-qwen36` (`qwen3.6`) for the semantic rubric.
`eval.medval_risk.json` uses `dgx-medval-4b` (`medval-4b:latest`) on port 18146
for the four-level risk assessment. The prompt and judge are independent settings.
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
- **OpenQA** sends the question text, candidate and reference to the configured
  judge, including when the two answer strings match exactly. Histories, tool
  outputs and image files stay out of this request. The judge never scores
  grounding or confidence. Choose one prompt per assessment.

| Judge prompt | What it measures | Score mapping |
| --- | --- | --- |
| `rubric` | Semantic agreement with the reference | correct 1, partial 0.5, incorrect 0 |
| `medval_risk` | Estimated severity of a discrepancy with the reference | level 1 → 1, 2 → 0.75, 3 → 0.25, 4 → 0 |

The risk mapping follows the earlier AMA implementation. Keep the raw level,
error type and reason in `metadata` and report the distribution with the score.
A normalized risk score is a reporting convention. The judges have no independent
clinical verification or full case context. Run both assessments on the same saved
OpenQA decisions to inspect agreement. The CDM defaults change both the judge
and the prompt. To isolate prompt effects, keep `judge_model` fixed across runs.

## Read an assessment

Each invocation gets a new `RUN/evaluations/<evaluation_id>/` directory.

| File | Contents |
| --- | --- |
| `config.json` | Selected dimension, resolved settings and judge identity including the prompt hash when used |
| `results.jsonl` | `EvaluationResult` rows with episode, observation, optional call index, dimension, evaluator, score, metrics and metadata |
| `metrics.json` | Run and evaluation IDs, dimension status, separate aggregates per evaluator and the existing output protocol checks for Answer |

Every expected question remains in the report. Missing, malformed, blank and
unexecuted answers score zero. A judge transport failure or an invalid response
after one parsing retry leaves `score` null. Such cases lower coverage and make
the assessment `incomplete` with a nonzero exit code. Inspect `judge_errors` and
`judge_parse_rate` alongside the mean. Rates include `num`, `den` and `value`,
with null values for empty denominators. The CLI reports aggregates only.
Keep all assessment files, especially judge explanations, with the restricted run.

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
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600 \
  --eval-config "$CDM/open_qa/eval.medval_risk.json"
```

Run Classification on the same sample in a separate runs directory.

```bash
ama run "$CDM/classification" --model dgx-qwen36 \
  --tools src/ama/importers/mimic_cdm_tools.py --split sample \
  --max-calls 24 --concurrency 4 --timeout 600 --runs-root "$RUNS/classification"
ama eval "$CLASSIFICATION_RUN" --dimension answer
```

Report label accuracy, semantic correctness and risk separately.

### OpenQA regression

The `mimic-cdm` sample uses `open_qa/` and the semantic rubric with DGX Qwen3.6
at temperature zero and thinking disabled. Regression preparation reads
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

The version `open-qa-100-seed42-v1` uses
`processed/ama-evaluation/mimic-cdm/open_qa/sample/`. The example checks
inputs without model calls. Execution also requires a pinned release and
[tool registration](regression/remote-tools.zh-CN.md) built against these locks.
The trusted operator sends only the question, reference and submitted answer
to the internal judge after inference. The offline scoring container verifies
the request digests and replays the matching replies. The reported
`open_qa_score` is the rubric mean. Judge failures make the assessment incomplete.
MedVAL risk remains a separate assessment.

**Deprecated** — `processed/mimic-iv-ext-clinical-decision-making/` and its
`mimic_cdm_paired/`, `mimic_cdm_interactive/` and `mimic_cdm_full_info/`
directories remain for historical records. The prior three-view scorer and
its regression inputs are retired. Old runs and sample files stay in place.

Use only services approved for the data. Check the workspace's retention,
training and human review settings against
[PhysioNet's guidance for MIMIC](https://www.physionet.org/news/post/llm-responsible-use/).
The [synthetic demo](../datasets/mimic_cdm_demo/README.md) shows how to
use a DashScope agent and the internal judge with the same registry.
