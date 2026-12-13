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

Use an authorized, processed CDM source and a restricted output directory.
The following builds 100 matched admissions, 25 per source label. The historical
[three-view benchmark](mimic-cdm-open-benchmark.md) remains the default when
`--paired-interactive` is omitted.

```bash
python -m ama.importers.mimic_cdm_benchmark --paired-interactive \
  --full-info "$PROCESSED/mimic_cdm_full_info" \
  --interactive "$PROCESSED/mimic_cdm_interactive" \
  --out "$PAIRED" --per-class 25 --seed 42

# Use the run path printed by each task for the matching evaluation.
ama run "$PAIRED/classification" --model dgx-qwen36 \
  --tools src/ama/importers/mimic_cdm_tools.py --split all \
  --max-calls 24 --concurrency 4 --timeout 600 --runs-root "$RUNS/classification"
ama run "$PAIRED/open_qa" --model dgx-qwen36 \
  --tools src/ama/importers/mimic_cdm_tools.py --split all \
  --max-calls 24 --concurrency 4 --timeout 600 --runs-root "$RUNS/open_qa"

# Omit the classification commands for an OpenQA-only experiment.
ama eval "$CLASSIFICATION_RUN" --dimension answer
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600
ama eval "$OPEN_QA_RUN" --dimension answer --timeout 600 \
  --eval-config "$PAIRED/open_qa/eval.medval_risk.json"
```

The two data directories have identical cases, histories, lab mappings and
tool access. Only the classification instructions list the four candidate
diseases. Both require a single diagnosis in `answer`. Each generated target
includes `instructions_sha256`, checked against the recorded inference prompt
to prevent switching answer keys across the two modes. When comparing modes, run each
independently and report classification accuracy separately from OpenQA grades.

### All processed admissions

Pass the existing ordered split to the same builder to keep every admission.
The output must be a new directory on the restricted volume.

```python
import json
from pathlib import Path
from ama.importers.mimic_cdm_benchmark import build_benchmark

source = Path("/path/to/processed/mimic-iv-ext-clinical-decision-making")
interactive = source / "mimic_cdm_interactive"
ids = json.loads((interactive / "dataset.json").read_text())["splits"]["all"]
build_benchmark(source / "mimic_cdm_full_info", interactive,
                source / "mimic_cdm_paired", paired_interactive=True, ids=ids)
```

Use only services approved for the data. Check the workspace's retention,
training and human review settings against
[PhysioNet's guidance for MIMIC](https://www.physionet.org/news/post/llm-responsible-use/).
The [synthetic demo](../datasets/mimic_cdm_demo/README.md) shows how to
use a DashScope agent and the internal judge with the same registry.
