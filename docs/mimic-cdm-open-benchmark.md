# Archived MIMIC-CDM three-view study

**Deprecated.** For new work, follow [MIMIC-CDM tasks and OpenQA regression](ama-evaluation.md#matched-mimic-cdm-runs).
The results below describe the retired three-view protocol and its lexical scoring rule.

This protocol separates three questions on the **same admissions**:

| View | Evidence available to the model | Main comparison |
| --- | --- | --- |
| HPI | Presenting history only; no tools | Starting diagnostic ability |
| Interactive | HPI, then examination/labs/imaging through tools | Benefit and cost of evidence acquisition |
| Full info | All source evidence in one observation; no tools | Diagnostic ability with complete evidence |

Every view requests the same free-text `answer.diagnosis`, citations, and brief summary.
No candidate labels appear in the prompt. The importer still selects admissions from four
source pathology groups, so this is **unprompted four-group diagnosis**, not an open-world
clinical diagnosis benchmark. It is also not closed-book: every view supplies case evidence.
The HPI view is the closest available low-evidence baseline.

The pilot used a balanced sample of 25 admissions per group with seed 42.
Each model saw the same admissions in each view. The automatic score mapped
a single unambiguous diagnosis to one of the four labels. Current OpenQA runs
use an LLM judge and have a separate baseline.

## Seed-42 pilot results (100 admissions, 2026-10-02)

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
