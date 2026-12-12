# Matched MIMIC-CDM diagnosis benchmark

This protocol separates three questions on the **same admissions**:

| View | Evidence available to the model | Main comparison |
| --- | --- | --- |
| HPI | Presenting history only; no tools | Starting diagnostic ability |
| Interactive | HPI, then examination/labs/imaging through tools | Benefit and cost of evidence acquisition |
| Full info | All source evidence in one observation; no tools | Diagnostic ability with complete evidence |

All three prompts ask for one diagnosis in `answer.label` from four named choices
(appendicitis, cholecystitis, diverticulitis, pancreatitis). The default scorer is
`classification_top1`. The original imported datasets `mimic_cdm_interactive` and
`mimic_cdm_full_info` use `answer.diagnosis` and the `mimic_cdm` scorer.

## Create a fixed, paired cohort

The builder reads existing processed MIMIC-CDM datasets; it does not reimport the raw CSVs
or call a model. It samples 25 admissions per source group with seed 42, independent of
model outcomes. All three generated datasets have identical admission order and hidden
targets. `benchmark.json` records that order and sampling rule.

```bash
PYTHONPATH=src python3 -m ama.importers.mimic_cdm_benchmark \
  --full-info /path/to/processed/mimic_cdm_full_info \
  --interactive /path/to/processed/mimic_cdm_interactive \
  --out /path/to/restricted/benchmark \
  --per-class 25 --seed 42
```

The generated views are `mimic_cdm_open_hpi`, `mimic_cdm_open_interactive`, and
`mimic_cdm_open_full_info`. Keep them and their run logs on storage authorized for
credentialed MIMIC data. The interactive tool adapter remains
`src/ama/importers/mimic_cdm_tools.py` and reads only that view's selected cases.
Before inspecting pilot outcomes, freeze an independent confirmation cohort:

```bash
PYTHONPATH=src python3 -m ama.importers.mimic_cdm_benchmark \
  --full-info /path/to/processed/mimic_cdm_full_info \
  --interactive /path/to/processed/mimic_cdm_interactive \
  --out /path/to/restricted/confirmation \
  --per-class 25 --seed 43 \
  --exclude-benchmark /path/to/restricted/benchmark/benchmark.json
```

## Run the multi-model, three-view matrix

Use the same model configuration within each model's three runs. Set temperature 0,
the same request timeout, and the same episode IDs and order. HPI and full-info have
no tools; interactive uses the MIMIC adapter. The batch runner processes one case at
a time, paces each request, retries HTTP 429, transient HTTP 5xx, and connection
timeouts with bounded backoff, saves each case,
and can resume by repeating the same command. `scripts/run_mimic_ext.sh` also
provides the sampling, run, evaluation, and pairwise comparison commands used
for the pilot below. Example for one model:

```bash
PYTHONPATH=src python3 -m scripts.mimic_cdm_batch \
  --dataset /path/to/restricted/benchmark/mimic_cdm_open_hpi \
  --model MODEL --out runs/open100/MODEL/hpi --delay 3
PYTHONPATH=src python3 -m scripts.mimic_cdm_batch \
  --dataset /path/to/restricted/benchmark/mimic_cdm_open_interactive \
  --model MODEL --out runs/open100/MODEL/interactive --delay 3 \
  --tools src/ama/importers/mimic_cdm_tools.py
PYTHONPATH=src python3 -m scripts.mimic_cdm_batch \
  --dataset /path/to/restricted/benchmark/mimic_cdm_open_full_info \
  --model MODEL --out runs/open100/MODEL/full_info --delay 3
```

Repeat for the other models. Each batch writes `batch.json` and a standard evaluated
run in `merged/`; raw one-case runs stay in `shards/`. Repeat a command to retry
failed cases after a quota reset. Do not treat transport failures as diagnostic mistakes.
Report both accuracy over all selected cases and completion/transport failures.
To compare two completed models at a time:

```bash
PYTHONPATH=src python3 -m scripts.mimic_cdm_compare \
  --model MODEL_A runs/open100/MODEL_A/hpi/merged \
    runs/open100/MODEL_A/interactive/merged runs/open100/MODEL_A/full_info/merged \
  --model MODEL_B runs/open100/MODEL_B/hpi/merged \
    runs/open100/MODEL_B/interactive/merged runs/open100/MODEL_B/full_info/merged \
  --out runs/paired-open-comparison.json
```

The comparison checks model configuration within each model, the actual system prompts,
matching case order and targets, benchmark protocol, timeout, tool availability, and
evaluation coverage. Read the
paired outcomes as:

- **Model difference:** compare models on full-info, with a paired case table.
- **Harness gain:** compare interactive against HPI for each model.
- **Evidence gap:** compare full-info against interactive for each model.

The comparison reports `accuracy` over all selected cases. A completed prediction
must match the reference label after case folding and whitespace normalization.
A bare string is accepted too. Check `valid_answer_rate`, `completion`, and
`output_quality` separately to distinguish invalid labels, missing decisions,
and protocol compliance.

## Optional diagnosis text scoring

For either the three benchmark views or the original imported datasets, use
`ama eval RUN --scorer open_qa` to compute exact match and token F1 on the diagnosis.
To add a model judge, run `ama eval RUN --scorer open_qa --judge-model MODEL` in
an environment authorized for the data. The judge receives the predicted and
reference diagnoses and an optional question. Treatment plans remain unscored.

On the two original imports, `ama eval RUN --judge-model MODEL` keeps
`diagnosis_accuracy` as the primary metric and adds the judge score. The default
`rubric` mode uses correct, partial and incorrect verdicts. Add
`--judge-mode medval_risk` for risk levels 1 through 4, scored as 1, 0.75, 0.25
and 0. Exact matches and blank answers skip the model. Check
`llm_judge_parse_rate` for the fraction of attempted judgments that parsed successfully.

Each evaluation overwrites `RUN/metrics.json`. Keep a copy of the default report
before rescoring. Paired comparisons require the current classification report
with `primary_metric` set to `accuracy`. Regenerate older reports with `ama eval RUN`.

## Seed-42 pilot results (100 admissions, 2026-10-02)

This historical pilot asked for a free-text `answer.diagnosis` without listing
candidate labels. Its lexical matching scores predate the current four-choice
protocol and should be reported separately.

The fixed cohort has 25 admissions from each of four source pathology groups.
All three models saw the same admissions in the same order across HPI,
interactive, and full-info views. Temperature was 0; batches used a 120-second
request timeout, 24 model calls per case, and a 3-second request delay. All nine
views finished with 100/100 completed decisions after bounded transport retries.

| Model | HPI correct | Interactive correct | Full-info correct | Interactive tool calls | Interactive reported tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| AntAngelMed2 | 55/100 | 81/100 | 83/100 | 478 | 1,480,834 |
| DeepSeek-v4-flash | 60/100 | 85/100 | 87/100 | 562 | 1,822,718 |
| GLM-5.3-flash | 51/100 | 84/100 | 88/100 | 574 | 1,993,335 |

Scores are conservative automatic matches to the source group. Interactive
access improved the score over HPI by 26, 25, and 33 cases respectively;
providing all information directly improved it by another 2, 2, and 4 cases.
The one-case full-info difference between DeepSeek and GLM does not establish a
model ranking. In full-info, 13 AntAngel, 8 DeepSeek, and 9 GLM answers still
need blinded review because they are ambiguous or outside the lexical mapping.

Formatting is a separate result. In the interactive view, strict JSON envelope
compliance was 100/100 for AntAngel, 0/100 for DeepSeek, and 39/100 for GLM.
DeepSeek's 100 interactive decisions were nevertheless recoverable from JSON
following prose. The requested `answer.diagnosis` object appeared in 0/100
AntAngel interactive answers and 100/100 for each other model. All interactive
citations used released IDs, but their support for clinical claims was not
adjudicated. The local comparison report is
`runs/mimic-cdm-open-v1-100-live/review.md`; credentialed case content and raw
run logs are not included in this repository.

## Validity checks before interpreting a model gap

Inspect a blinded sample of the HPI, examination, and imaging text for labels,
discharge information, or later-care clues. The source lacks event timestamps for some
extracted fields. Do not select cases from previous model failures or successes; that
would bias a new comparison. Keep the episode list fixed, review unmapped diagnoses
without knowing model identity, and repeat on a held-out cohort before claiming
general model superiority. Differences in server load, 429 rates, context limits, and
provider thinking settings also limit attribution.
